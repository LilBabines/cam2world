"""Télécharger des couches de référence depuis un service WMS.

Par défaut : la Géoplateforme de l'IGN (photographies aériennes jusqu'à 20 cm, images
satellite, modèles d'altitude LiDAR HD ; Licence Ouverte Etalab 2.0), sans clé ni compte.
La zone demandée est découpée en dalles (le service limite la taille d'une image),
téléchargées une à une et assemblées dans un GeoTIFF directement utilisable avec --layer.

    cam2world fetch --like sat.tif --out lavezzi.tif             # une couche, même emprise que sat.tif
    cam2world fetch --like sat.tif --all --out-dir lavezzi/      # toutes les prises de vue de la zone
    cam2world fetch --like sat.tif --all lidar --out-dir lavezzi/   # relief LiDAR HD + ombrage
    cam2world fetch --list ORTHO                                 # noms des couches du service

Le nom du style, les projections acceptées et la résolution native de chaque couche sont lus
dans la description du service (GetCapabilities), pas supposés.
"""
from __future__ import annotations

import datetime
import difflib
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import warnings
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field

import numpy as np

IGN_WMS = "https://data.geopf.fr/wms-r"
IGN_LAYER = "ORTHOIMAGERY.ORTHOPHOTOS"
IGN_CREDIT = "IGN, Licence Ouverte Etalab 2.0"
MAX_TILE = 4000              # px par requête ; le service de l'IGN refuse au-delà de 5010
PREVIEW_PX = 768             # plus grand côté des aperçus
WARN_PIXELS = 300e6          # la couche est chargée en entier en mémoire par les autres commandes
MAX_PIXELS = 1500e6
NODATA_BELOW = -1000.0       # altitudes : tout ce qui est en dessous est une absence de donnée

# Sélections toutes faites pour --all : (débuts de nom acceptés, fragments exclus)
PRESETS = {
    "photos": (("ORTHOIMAGERY.ORTHOPHOTOS",), (".IRC", "RESTRICTEDAREAS")),
    "irc": (("ORTHOIMAGERY.ORTHOPHOTOS.IRC", "HR.ORTHOIMAGERY.ORTHOPHOTOS"), ()),
    "pleiades": (("ORTHOIMAGERY.ORTHO-SAT.PLEIADES",), ()),
    "spot": (("ORTHOIMAGERY.ORTHO-SAT.SPOT",), ()),
    "lidar": (("IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
               "IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.SHADOW"), ()),
}
DEFAULT_SELECTION = "photos"

# pyramide Web Mercator (celle des couches en EPSG:3857) : niveau 0, origine de la grille
MERC_ORIGIN = 20037508.342789244
MERC_RES0 = 156543.03392804097
MERC_SCALE0 = 559082264.0287178


class FetchError(RuntimeError):
    pass


class Refused(FetchError):
    """Le service a répondu par un message d'erreur au lieu d'une image."""


@dataclass
class LayerInfo:
    name: str
    title: str = ""
    styles: list = field(default_factory=list)
    crs: list = field(default_factory=list)          # projections acceptées (héritage compris)
    native_crs: str = ""                             # projection déclarée par la couche elle-même
    geo_bbox: tuple = None                           # (ouest, sud, est, nord) en degrés, ou None
    min_scale: float = None                          # MinScaleDenominator


# ---------------------------------------------------------------------------- géométrie
def _utm_crs(lon, lat):
    from pyproj import CRS
    from pyproj.aoi import AreaOfInterest
    from pyproj.database import query_utm_crs_info
    infos = query_utm_crs_info(datum_name="WGS 84", area_of_interest=AreaOfInterest(lon, lat, lon, lat))
    if not infos:
        raise FetchError(f"Pas de zone UTM pour lat={lat:.3f} lon={lon:.3f} : précisez --crs.")
    return CRS.from_epsg(infos[0].code)


def bbox_like(path):
    """Emprise (lon_min, lat_min, lon_max, lat_max) d'un raster géoréférencé existant."""
    import rasterio
    from rasterio.warp import transform_bounds
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            ds = rasterio.open(path)
        except Exception as e:
            raise FetchError(f"{path} : illisible ({e})")
        with ds:
            if ds.crs is None or ds.transform.is_identity:
                raise FetchError(f"{path} n'est pas géoréférencé : utilisez --bbox ou --center.")
            return transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)


def bbox_around(lat, lon, size_x, size_y=None):
    """Emprise lon/lat d'un rectangle de size_x par size_y mètres centré sur (lat, lon)."""
    from pyproj import Transformer
    from rasterio.warp import transform_bounds
    crs = _utm_crs(lon, lat)
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(lon, lat)
    hx, hy = size_x / 2, (size_y or size_x) / 2
    return transform_bounds(crs, "EPSG:4326", x - hx, y - hy, x + hx, y + hy, densify_pts=21)


def plan(bbox_lonlat, res, crs=None, margin=0.0):
    """Grille de sortie pour une emprise lon/lat : (crs, x_gauche, y_haut, largeur_px, hauteur_px).
    L'origine est calée sur un multiple de `res` : deux couches téléchargées sur la même zone
    à la même résolution tombent exactement sur la même grille."""
    from pyproj import CRS
    from rasterio.warp import transform_bounds
    lon0, lat0, lon1, lat1 = bbox_lonlat
    if not (lon0 < lon1 and lat0 < lat1):
        raise FetchError(f"Emprise vide : {bbox_lonlat} (attendu lon_min,lat_min,lon_max,lat_max)")
    crs = CRS.from_user_input(crs) if crs else _utm_crs((lon0 + lon1) / 2, (lat0 + lat1) / 2)
    if crs.is_geographic:
        raise FetchError("--crs doit être un CRS projeté en mètres (UTM, Lambert-93...).")
    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", crs, lon0, lat0, lon1, lat1, densify_pts=21)
    xmin, ymin, xmax, ymax = xmin - margin, ymin - margin, xmax + margin, ymax + margin
    x0 = math.floor(xmin / res) * res
    y1 = math.ceil(ymax / res) * res
    width = max(1, math.ceil((xmax - x0) / res - 1e-9))
    height = max(1, math.ceil((y1 - ymin) / res - 1e-9))
    return crs, x0, y1, width, height


def plan_native(info, bbox_lonlat, margin=0.0):
    """Grille d'origine de la couche sur la zone : (crs, x_gauche, y_haut, largeur_px, hauteur_px,
    pas de la grille, pas au sol), ou None si la couche n'annonce pas de grille projetée.
    Demander l'image sur cette grille évite tout rééchantillonnage : chaque pixel reçu est un
    pixel de la donnée publiée. Deux cas : pyramide Web Mercator (EPSG:3857), au niveau le plus
    fin annoncé ; projection métrique native (Lambert-93 pour le LiDAR HD), au pas natif."""
    from pyproj import CRS
    from rasterio.warp import transform_bounds
    if not info.min_scale or not info.native_crs:
        return None
    try:
        crs = CRS.from_user_input(info.native_crs)
    except Exception:
        return None
    if not crs.is_projected:
        return None
    lon0, lat0, lon1, lat1 = bbox_lonlat
    xmin, ymin, xmax, ymax = transform_bounds("EPSG:4326", crs, lon0, lat0, lon1, lat1, densify_pts=21)
    if crs.to_epsg() == 3857:
        k = math.cos(math.radians((lat0 + lat1) / 2))            # mètres Mercator -> mètres au sol
        level = round(math.log2(MERC_SCALE0 / info.min_scale))
        step = MERC_RES0 / 2 ** level
        xmin, ymin, xmax, ymax = xmin - margin / k, ymin - margin / k, xmax + margin / k, ymax + margin / k
        x0 = -MERC_ORIGIN + math.floor((xmin + MERC_ORIGIN) / step) * step
        y1 = MERC_ORIGIN - math.floor((MERC_ORIGIN - ymax) / step) * step
        ground = step * k
    else:
        if crs.axis_info[0].unit_name not in ("metre", "meter"):
            return None
        step = round(info.min_scale * 0.00028, 2)
        if step <= 0:
            return None
        xmin, ymin, xmax, ymax = xmin - margin, ymin - margin, xmax + margin, ymax + margin
        x0 = math.floor(xmin / step) * step
        y1 = math.ceil(ymax / step) * step
        ground = step
    width = max(1, math.ceil((xmax - x0) / step - 1e-9))
    height = max(1, math.ceil((y1 - ymin) / step - 1e-9))
    return crs, x0, y1, width, height, step, ground


def _crs_code(crs):
    epsg = crs.to_epsg()
    if epsg is None:
        raise FetchError("Le CRS demandé n'a pas de code EPSG : le service WMS ne peut pas le recevoir.")
    return f"EPSG:{epsg}"


def hillshade(z, res, azimuth=315.0, altitude=45.0):
    """Ombrage (uint8) d'une grille d'altitudes : soleil au nord-ouest, comme sur une carte.
    Les absences de donnée sont rendues en noir."""
    z = np.asarray(z, np.float32)
    bad = ~np.isfinite(z) | (z < NODATA_BELOW)
    if bad.all():
        return np.zeros(z.shape, np.uint8)
    zf = np.where(bad, z[~bad].min(), z)
    d_south, d_east = np.gradient(zf, res)                     # les lignes vont vers le sud
    d_north = -d_south
    az, alt = math.radians(azimuth), math.radians(altitude)
    light = (math.sin(az) * math.cos(alt), math.cos(az) * math.cos(alt), math.sin(alt))   # est, nord, haut
    shade = (-d_east * light[0] - d_north * light[1] + light[2]) / np.sqrt(d_east ** 2 + d_north ** 2 + 1)
    out = (np.clip(shade, 0, 1) * 255).astype(np.uint8)
    out[bad] = 0
    return out


# ---------------------------------------------------------------------------- dialogue avec le service
def _http_get(url, timeout=120, retries=3):
    """(octets, code HTTP). Une réponse d'erreur du service est rendue telle quelle
    (c'est elle qui contient l'explication) ; une panne réseau est réessayée."""
    req = urllib.request.Request(url, headers={"User-Agent": "cam2world-fetch"})
    last = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(), r.status
        except urllib.error.HTTPError as e:
            body = e.read()
            if e.code < 500 or attempt == retries - 1:
                return body, e.code
            last = e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
        time.sleep(2 * (attempt + 1))
    raise FetchError(f"Service injoignable après {retries} essais : {last}")


def _service_message(data):
    """Texte d'une réponse d'erreur WMS (ServiceException), ou None si ce n'est pas une erreur."""
    head = data[:300].lstrip().lower()
    if not head.startswith((b"<?xml", b"<serviceexception", b"<html", b"<!doctype", b"{")):
        return None
    text = data.decode("utf-8", "replace")
    m = re.search(r"<ServiceException[^>]*>(.*?)</ServiceException>", text, re.S)
    msg = m.group(1) if m else re.sub(r"<[^>]+>", " ", text)
    return " ".join(msg.split())[:300]


def _local(tag):
    return tag.rsplit("}", 1)[-1]


def capabilities(url=IGN_WMS):
    """Description du service : {nom de couche: LayerInfo}, dans l'ordre du document."""
    q = urllib.parse.urlencode(dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetCapabilities"))
    data, status = _http_get(f"{url}?{q}")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise FetchError(f"Description du service illisible (HTTP {status}) : {e}")
    layers = {}

    def walk(node, crs_up, styles_up):
        name = title = None
        own_crs, own_styles, geo, min_scale, children = [], [], None, None, []
        for ch in node:
            tag = _local(ch.tag)
            if tag == "Name":
                name = (ch.text or "").strip()
            elif tag == "Title":
                title = (ch.text or "").strip()
            elif tag in ("CRS", "SRS"):
                own_crs += (ch.text or "").split()
            elif tag == "Style":
                own_styles += [(s.text or "").strip() for s in ch if _local(s.tag) == "Name"]
            elif tag == "EX_GeographicBoundingBox":
                v = {_local(b.tag): float(b.text) for b in ch if b.text}
                try:
                    geo = (v["westBoundLongitude"], v["southBoundLatitude"],
                           v["eastBoundLongitude"], v["northBoundLatitude"])
                except KeyError:
                    geo = None
            elif tag == "MinScaleDenominator":
                try:
                    min_scale = float(ch.text)
                except (TypeError, ValueError):
                    pass
            elif tag == "Layer":
                children.append(ch)
        crs = list(dict.fromkeys(crs_up + own_crs))
        styles = list(dict.fromkeys(own_styles + styles_up))
        if name and name not in layers:
            layers[name] = LayerInfo(name, title or "", styles, crs, own_crs[0] if own_crs else "", geo, min_scale)
        for ch in children:
            walk(ch, crs, styles)

    for el in root.iter():
        if _local(el.tag) == "Capability":
            for ch in el:
                if _local(ch.tag) == "Layer":
                    walk(ch, [], [])
    if not layers:
        raise FetchError(f"Aucune couche dans la description du service {url}"
                         + (f" : {_service_message(data)}" if _service_message(data) else ""))
    return layers


def list_layers(url=IGN_WMS, pattern=None, caps=None):
    """Noms des couches du service dont le nom contient `pattern` (insensible à la casse)."""
    caps = caps or capabilities(url)
    return [n for n in caps if not pattern or pattern.lower() in n.lower()]


def select_layers(caps, selection):
    """Couches désignées par une sélection : noms de PRESETS et/ou fragments de nom, séparés par
    des virgules. Retourne les noms dans l'ordre du service."""
    keep = []
    for name in caps:
        for token in (t.strip() for t in selection.split(",") if t.strip()):
            if token.lower() in PRESETS:
                starts, excluded = PRESETS[token.lower()]
                ok = name.startswith(starts) and not any(x in name for x in excluded)
            else:
                ok = token.lower() in name.lower()
            if ok:
                keep.append(name)
                break
    return keep


def _layer_info(caps, wms_layer):
    if wms_layer in caps:
        return caps[wms_layer]
    near = difflib.get_close_matches(wms_layer, list(caps), n=6, cutoff=0.5)
    near += [n for n in caps if wms_layer.lower() in n.lower() and n not in near][:6]
    raise FetchError(f"Le service n'a pas de couche « {wms_layer} »."
                     + (f" Noms proches : {', '.join(near)}" if near else " Voir --list."))


def _styles(info):
    """Styles à essayer, le plus neutre d'abord."""
    s = list(info.styles)
    if "normal" in s:
        s.remove("normal")
        s.insert(0, "normal")
    return s or [""]


def native_res(info, lat):
    """Résolution au sol (m) la plus fine annoncée par le service pour cette couche, ou None."""
    if not info.min_scale:
        return None
    r = info.min_scale * 0.00028                     # définition OGC : un pixel = 0,28 mm
    if info.native_crs.endswith(":3857"):
        r *= math.cos(math.radians(lat))             # pyramide Web Mercator : mètres à l'équateur
    return r


def _decode(data, width, height):
    """Image renvoyée par le service -> tableau (bandes, hauteur, largeur).
    uint8 à 3 bandes (RVB) pour une image, float32 à 1 bande pour des altitudes."""
    from rasterio.io import MemoryFile
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with MemoryFile(data) as mem, mem.open() as ds:
                arr = ds.read()
    except Exception as e:
        raise FetchError(f"réponse du service illisible ({len(data)} octets) : {e}")
    if arr.shape[1:] != (height, width):
        raise FetchError(f"le service a renvoyé {arr.shape[2]}x{arr.shape[1]} px au lieu de {width}x{height}")
    if arr.dtype == np.uint8:
        if arr.shape[0] < 3:
            arr = np.repeat(arr[:1], 3, axis=0)
        return np.ascontiguousarray(arr[:3])
    return arr[:1].astype(np.float32)


def _getmap(url, layer, style, code, bbox, width, height, fmt):
    q = urllib.parse.urlencode(dict(
        SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", LAYERS=layer, STYLES=style, FORMAT=fmt,
        CRS=code, BBOX=",".join(f"{v:.4f}" for v in bbox), WIDTH=width, HEIGHT=height))
    data, status = _http_get(f"{url}?{q}")
    msg = _service_message(data)
    if msg is None and status >= 400:
        msg = f"erreur HTTP {status}"
    if msg is not None:
        raise Refused(msg)
    return _decode(data, width, height), len(data)


def _probe(url, info, bbox_lonlat, crs, fmt, margin=0.0, native=False):
    """Petit aperçu de la zone. Sert aussi à trouver une projection et un style que le service
    accepte pour cette couche. Retourne (crs, style, aperçu, résolution de l'aperçu)."""
    lon0, lat0, lon1, lat1 = bbox_lonlat
    if crs:
        candidates = [crs]
    else:
        candidates = [_utm_crs((lon0 + lon1) / 2, (lat0 + lat1) / 2)]
        grid = plan_native(info, bbox_lonlat, margin) if native else None
        if grid:
            candidates.insert(0, grid[0])                  # la grille d'origine d'abord
        if "EPSG:2154" in info.crs and 41 <= (lat0 + lat1) / 2 <= 51.5 and -5.5 <= (lon0 + lon1) / 2 <= 10:
            from pyproj import CRS
            candidates.append(CRS.from_epsg(2154))         # Lambert-93 : la France métropolitaine
    first = None
    for cand in candidates:
        c, x0, y1, w, h = plan(bbox_lonlat, 1.0, cand, margin)
        res = max(w, h) / PREVIEW_PX
        c, x0, y1, w, h = plan(bbox_lonlat, res, cand, margin)
        bbox = (x0, y1 - h * res, x0 + w * res, y1)
        for style in _styles(info):
            try:
                arr, _ = _getmap(url, info.name, style, _crs_code(c), bbox, w, h, fmt)
                return c, style, arr, res
            except Refused as e:
                first = first or e
    raise Refused(str(first))


def is_empty(arr):
    """Vrai si l'aperçu ne montre rien : couleur unie, ou altitudes absentes partout."""
    if arr.dtype == np.uint8:
        return float(arr.std()) < 2.0
    ok = np.isfinite(arr) & (arr > NODATA_BELOW)
    return ok.mean() < 0.01 or float(arr[ok].std()) < 0.05


def _to_image(arr, res):
    """Tableau téléchargé -> image BGR uint8 pour un aperçu."""
    if arr.dtype == np.uint8:
        return np.ascontiguousarray(np.moveaxis(arr, 0, -1)[:, :, ::-1])
    return np.repeat(hillshade(arr[0], res)[:, :, None], 3, axis=2)


def _safe_name(layer):
    return re.sub(r"[^A-Za-z0-9._-]+", "_", layer)


# ---------------------------------------------------------------------------- une couche
def fetch(out, bbox_lonlat, res=0.2, url=IGN_WMS, wms_layer=IGN_LAYER, crs=None, fmt="image/geotiff",
          margin=0.0, credit=None, log=print, caps=None, probe=None, native=False, require_content=False):
    """Télécharge `bbox_lonlat` à `res` m/pixel dans le GeoTIFF `out`.
    Avec native=True, la couche est demandée sur sa grille d'origine (voir plan_native), sans
    rééchantillonnage ; `res` ne sert alors que si la couche n'annonce pas de grille.
    Une couche d'altitudes est écrite en float32, accompagnée de son ombrage `<out>_ombrage.tif`.
    require_content : échouer si l'aperçu de la zone est vide, plutôt que d'écrire une image unie.
    Retourne un dictionnaire : path, width, height, crs, kind ('image' ou 'altitude'), shade."""
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    info = _layer_info(caps or capabilities(url), wms_layer)
    try:
        crs_ok, style, preview, _ = probe or _probe(url, info, bbox_lonlat, crs, fmt, margin, native)
    except Refused as e:
        raise FetchError(f"le service a refusé la couche {wms_layer} : {e}")
    if require_content and is_empty(preview):
        raise FetchError(f"la couche {wms_layer} ne montre rien sur cette zone (hors de la couverture du service ?)")
    grid = plan_native(info, bbox_lonlat, margin) if native and not crs else None
    if grid and _crs_code(grid[0]) == _crs_code(crs_ok):
        crs_ok, x0, y1, width, height, res, ground = grid
        how = f"grille d'origine, {ground:.3g} m au sol"
    else:
        crs_ok, x0, y1, width, height = plan(bbox_lonlat, res, crs_ok, margin)
        ground = res
        how = f"{res:g} m" + (" (grille d'origine indisponible : rééchantillonné)" if native else "")
    code = _crs_code(crs_ok)
    npx = width * height
    if npx > MAX_PIXELS:
        raise FetchError(f"zone de {width}x{height} px ({npx / 1e6:.0f} millions) : trop grand. "
                         f"Réduisez la zone ou augmentez --res.")
    cols = [(c, min(MAX_TILE, width - c)) for c in range(0, width, MAX_TILE)]
    rows = [(r, min(MAX_TILE, height - r)) for r in range(0, height, MAX_TILE)]
    total = len(cols) * len(rows)
    log(f"[fetch] {wms_layer} — {width}x{height} px, {how} ({width * ground:.0f} x {height * ground:.0f} m, "
        f"{npx / 1e6:.0f} millions de pixels) en {code}, {total} dalle(s)")
    if npx > WARN_PIXELS:
        log("[fetch] ATTENTION : couche très grande, les autres commandes la chargent en entier en mémoire")

    tmp = out + ".partiel"
    dst, n, uniform, kind = None, 0, 0, "image"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for r, th in rows:
                for c, tw in cols:
                    bbox = (x0 + c * res, y1 - (r + th) * res, x0 + (c + tw) * res, y1 - r * res)
                    try:
                        arr, nbytes = _getmap(url, wms_layer, style, code, bbox, tw, th, fmt)
                    except Refused as e:
                        raise FetchError(f"le service a refusé la dalle {n + 1}/{total} de {wms_layer} : {e}")
                    if dst is None:
                        kind = "image" if arr.dtype == np.uint8 else "altitude"
                        profile = dict(driver="GTiff", width=width, height=height, count=arr.shape[0],
                                       dtype=arr.dtype.name, crs=rasterio.crs.CRS.from_string(code),
                                       transform=from_origin(x0, y1, res, res), tiled=True, blockxsize=512,
                                       blockysize=512, compress="deflate", BIGTIFF="IF_SAFER")
                        if kind == "image":
                            profile.update(predictor=2, photometric="RGB")
                        else:
                            profile.update(predictor=3, nodata=-99999.0)
                        dst = rasterio.open(tmp, "w", **profile)
                    elif arr.dtype.name != dst.dtypes[0]:
                        raise FetchError("le service a changé de type d'image d'une dalle à l'autre")
                    if kind == "altitude":
                        arr = np.where(np.isfinite(arr) & (arr > NODATA_BELOW), arr, -99999.0).astype(np.float32)
                    uniform += int(arr.min() == arr.max())
                    dst.write(arr, window=Window(c, r, tw, th))
                    n += 1
                    log(f"[fetch]   dalle {n}/{total} ({tw}x{th} px, {nbytes / 1e6:.1f} Mo)")
            if credit is None:
                credit = IGN_CREDIT if url == IGN_WMS else ""
            dst.update_tags(SOURCE=url, WMS_LAYER=wms_layer, WMS_TITLE=info.title, CREDIT=credit,
                            FETCHED=datetime.date.today().isoformat())
            dst.close()
            dst = None
        os.replace(tmp, out)
    finally:
        if dst is not None:
            dst.close()
        if os.path.exists(tmp):
            os.remove(tmp)
    if uniform:
        log(f"[fetch]   {uniform} dalle(s) sans contenu (zone hors couverture ou uniforme)")

    result = dict(path=out, width=width, height=height, crs=code, kind=kind, shade=None, res=ground,
                  native=bool(grid))
    if kind == "altitude":
        shade = os.path.splitext(out)[0] + "_ombrage.tif"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(out) as src:
                hs = hillshade(src.read(1), ground)
                prof = src.profile
            prof.update(count=1, dtype="uint8", nodata=None, predictor=2)
            with rasterio.open(shade, "w", **prof) as d:
                d.write(hs, 1)
                d.update_tags(SOURCE=url, WMS_LAYER=wms_layer, CREDIT=credit, DERIVED="ombrage, soleil au nord-ouest")
        result["shade"] = shade
        log(f"[fetch]   altitudes en mètres dans {out} ; ombrage (à passer à --layer) dans {shade}")
    return result


# ---------------------------------------------------------------------------- toutes les couches d'une zone
def _contact_sheet(path, items, thumb=420, per_row=4):
    """Planche-contact : une vignette par couche, avec son nom et son état."""
    import cv2
    cells = []
    for name, img, status in items:
        k = thumb / max(img.shape[:2])
        im = cv2.resize(img, (max(1, round(img.shape[1] * k)), max(1, round(img.shape[0] * k))),
                        interpolation=cv2.INTER_AREA)
        cell = np.full((thumb + 46, thumb, 3), 24, np.uint8)
        oy, ox = (thumb - im.shape[0]) // 2, (thumb - im.shape[1]) // 2
        cell[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        short = name.replace("ORTHOIMAGERY.", "").replace("ELEVATION.ELEVATIONGRIDCOVERAGE.", "")
        cv2.putText(cell, short[:44], (6, thumb + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(cell, status[:52], (6, thumb + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 220, 255), 1, cv2.LINE_AA)
        cells.append(cell)
    per_row = min(per_row, len(cells))
    while len(cells) % per_row:
        cells.append(np.full_like(cells[0], 24))
    rows = [np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)]
    cv2.imwrite(path, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])


def fetch_all(out_dir, bbox_lonlat, selection=DEFAULT_SELECTION, res=0.2, url=IGN_WMS, crs=None,
              fmt="image/geotiff", margin=0.0, preview_only=False, overwrite=False, log=print,
              native=False, native_max=None):
    """Télécharge dans `out_dir` toutes les couches de la sélection qui montrent quelque chose
    sur la zone. Pour chaque couche : un aperçu d'abord, qui écarte les couches vides, celles
    que le service refuse et les doublons ; puis le téléchargement à la résolution voulue (jamais
    plus fine que la résolution native annoncée par le service). Une planche-contact
    `apercu.jpg` montre toutes les couches trouvées côte à côte.
    native_max : ne garder que les images dont la résolution native est au moins aussi fine
    (les couches d'altitudes ne sont pas concernées). native : grille d'origine, voir fetch().
    Retourne la liste des résultats : dict(layer, status, path, res, detail)."""
    import cv2
    caps = capabilities(url)
    names = select_layers(caps, selection)
    if not names:
        raise FetchError(f"Aucune couche du service ne correspond à « {selection} ». "
                         f"Sélections toutes faites : {', '.join(PRESETS)} ; ou un fragment de nom (voir --list).")
    lon0, lat0, lon1, lat1 = bbox_lonlat
    lat = (lat0 + lat1) / 2
    os.makedirs(os.path.join(out_dir, "apercus"), exist_ok=True)
    log(f"[fetch] {len(names)} couche(s) à examiner sur la zone ; aperçus dans {os.path.join(out_dir, 'apercus')}")

    results, seen, sheet = [], [], []
    for name in names:
        info = caps[name]
        rec = dict(layer=name, title=info.title, status="", path=None, res=None, detail="")
        results.append(rec)
        g = info.geo_bbox
        if g and (g[2] < lon0 or g[0] > lon1 or g[3] < lat0 or g[1] > lat1):
            rec.update(status="hors zone", detail="emprise de la couche ailleurs")
            continue
        try:
            probe = _probe(url, info, bbox_lonlat, crs, fmt, margin, native)
        except FetchError as e:
            rec.update(status="refusée", detail=str(e))
            log(f"[fetch]   {name} : refusée par le service ({e})")
            continue
        _, _, arr, pres = probe
        if is_empty(arr):
            rec.update(status="vide", detail="rien sur la zone")
            continue
        nat = native_res(info, lat)
        if native_max and arr.dtype == np.uint8 and nat and nat > native_max * 1.02:
            rec.update(status="trop grossière", detail=f"résolution native ~{nat:.2f} m")
            continue
        img = _to_image(arr, pres)
        twin = next((n for n, im in seen if im.shape == img.shape
                     and float(np.abs(im.astype(np.int16) - img).mean()) < 0.5), None)
        if twin:
            rec.update(status="doublon", detail=f"même image que {twin}")
            log(f"[fetch]   {name} : même image que {twin}, non téléchargée")
            continue
        seen.append((name, img))
        cv2.imwrite(os.path.join(out_dir, "apercus", _safe_name(name) + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        grid = plan_native(info, bbox_lonlat, margin) if native and not crs else None
        if grid and _crs_code(grid[0]) == _crs_code(probe[0]):
            use = res
            note = f"grille d'origine, {grid[6]:.3g} m"
        else:
            use = res if not nat else max(res, round(nat / 0.05) * 0.05)
            note = f"{use:g} m" + (f" (natif ~{nat:.2f} m)" if nat else " (résolution native non annoncée)")
        rec["res"] = use
        if preview_only:
            rec.update(status="aperçu", detail=note)
            sheet.append((name, img, f"apercu seul - {note}"))
            log(f"[fetch]   {name} : image trouvée, {note}")
            continue
        out = os.path.join(out_dir, _safe_name(name) + ".tif")
        if os.path.exists(out) and not overwrite:
            rec.update(status="déjà là", path=out, detail=note)
            sheet.append((name, img, f"deja telecharge - {note}"))
            log(f"[fetch]   {name} : {out} existe déjà (--overwrite pour le refaire)")
            continue
        try:
            got = fetch(out, bbox_lonlat, res=use, url=url, wms_layer=name, crs=crs, fmt=fmt, margin=margin,
                        log=log, caps=caps, probe=probe, native=native)
        except FetchError as e:
            rec.update(status="échec", detail=str(e))
            sheet.append((name, img, "echec du telechargement"))
            log(f"[fetch]   {name} : échec ({e})")
            continue
        rec.update(status="téléchargée", path=got["shade"] or got["path"], detail=note)
        sheet.append((name, img, f"{os.path.basename(got['path'])} - {note}"))

    if sheet:
        _contact_sheet(os.path.join(out_dir, "apercu.jpg"), sheet)
        log(f"[fetch] planche-contact : {os.path.join(out_dir, 'apercu.jpg')}")
    return results
