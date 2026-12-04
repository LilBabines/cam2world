"""Couche de référence géoréférencée : conversion pixels <-> repère sol métrique.

La couche est la « vue de dessus » sur laquelle on projette la caméra. N'importe quel raster
lisible par GDAL/rasterio convient : image satellite ou aérienne, orthophoto drone, carte
marine, export de tuiles, ombrage de MNT... en GeoTIFF, JPEG2000, VRT, PNG/JPEG + fichier
monde, etc.

Repère sol (X = est, Y = nord, mètres) :
  * couche en UTM : son CRS est gardé tel quel ;
  * tout autre CRS (degrés, Web Mercator, Lambert, pieds...) : zone UTM (WGS84) du centre de
    la couche. Les distances y sont justes à mieux que 0,1 % près, ce qui n'est pas le cas de
    Web Mercator (+33 % à 41° de latitude) ni d'un CRS en pieds ;
  * `metric_crs=` impose le repère sol : c'est ce qui permet de réutiliser un modèle calibré
    sur une couche pour projeter sur une autre couche, quel que soit son CRS ;
  * géoréférencement sans CRS (fichier monde seul) : coordonnées de la couche prises telles
    quelles, supposées en mètres, sans conversion lat/lon possible ;
  * image simple (PNG/JPG) + résolution au sol `gsd` (m/pixel) : repère local
    X = col * gsd, Y = -row * gsd (nord en haut de l'image).

Convention pixel (celle de GDAL) : coordonnées continues, (0, 0) = coin haut-gauche du pixel
(0, 0), donc le centre du pixel (c, r) est en (c + 0.5, r + 0.5). `pixel_to_ground` et
`ground_to_pixel` sont exactement inverses l'une de l'autre.
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import cv2

try:
    import rasterio
    _HAS_RIO = True
except ImportError:  # pragma: no cover
    _HAS_RIO = False


def _affine_apply(t, cols, rows):
    """Applique une transformation affine (a, b, c, d, e, f) à des colonnes/lignes. Écrit à la
    main : l'opérateur `*` du paquet affine est en cours de dépréciation au profit de `@`."""
    return t.a * cols + t.b * rows + t.c, t.d * cols + t.e * rows + t.f


def _to_bgr8(ds):
    """Contenu d'un raster ouvert -> image BGR uint8 (convention OpenCV) pour l'affichage."""
    interp = [c.name for c in ds.colorinterp]
    cmap = None
    if ds.count == 1:
        try:
            cmap = ds.colormap(1)
        except ValueError:
            cmap = None
    if cmap is not None and ds.dtypes[0] == "uint8":            # raster à palette (carte scannée)
        lut = np.zeros((256, 3), np.uint8)
        for k, rgba in cmap.items():
            if 0 <= k < 256:
                lut[k] = rgba[2], rgba[1], rgba[0]
        return lut[ds.read(1)]
    if ds.count >= 3:
        if all(n in interp for n in ("red", "green", "blue")):
            idx = [interp.index(n) + 1 for n in ("blue", "green", "red")]
        else:
            idx = [3, 2, 1]
        img = np.moveaxis(ds.read(idx), 0, -1)
    else:                                                        # une bande : niveaux de gris
        img = np.repeat(ds.read(1)[:, :, None], 3, axis=2)
    if img.dtype != np.uint8:                                    # MNT, 16 bits... : étirement 1-99 %
        sample = img[::4, ::4].astype(np.float64)
        sample = sample[np.isfinite(sample)]
        if ds.nodata is not None:
            sample = sample[sample != ds.nodata]
        lo, hi = np.percentile(sample, [1, 99]) if sample.size else (0.0, 1.0)
        img = np.nan_to_num((img.astype(np.float32) - lo) / max(hi - lo, 1e-6) * 255)
        img = np.clip(img, 0, 255).astype(np.uint8)
    return img


class GeoLayer:
    """Couche de référence : image d'affichage (`img`, BGR uint8) + géoréférencement."""

    def __init__(self, path, gsd=None, metric_crs=None):
        self.path = path
        self.transform = None       # affine pixel -> coordonnées natives de la couche
        self.crs = None             # CRS natif (pyproj.CRS) ou None
        self.metric_crs = None      # CRS du repère sol (pyproj.CRS) ou None
        self.gsd_fallback = gsd
        self._rio_crs = None
        self._to_metric = self._from_metric = None
        self._ll_to_metric = self._metric_to_ll = None

        img = self._read_georeferenced(path) if _HAS_RIO else None
        if img is None:
            img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            if not os.path.exists(path):
                raise FileNotFoundError(path)
            raise ValueError(f"{path} : format d'image illisible"
                             + ("" if _HAS_RIO else " (installez rasterio pour les formats géoréférencés)"))
        self.img = np.ascontiguousarray(img)
        self.h, self.w = self.img.shape[:2]
        if self.transform is None:
            if gsd is None:
                raise ValueError(
                    f"{path} : couche non géoréférencée, fournir gsd (m/pixel)."
                    + ("" if _HAS_RIO else " rasterio n'est pas installé : sans lui le "
                       "géoréférencement des fichiers n'est pas lu (pip install rasterio pyproj)."))
        else:
            self._setup_metric_frame(metric_crs)
        g = self.gsd()
        if not (1e-4 < g < 1e4):
            raise ValueError(f"Résolution calculée = {g:g} m/px : le repère sol n'est pas métrique. "
                             f"Vérifiez le géoréférencement de la couche (CRS lu : {self.crs}).")

    # ---------- lecture ----------
    def _read_georeferenced(self, path):
        """Lit la couche avec rasterio si elle est géoréférencée ; None sinon (image simple)."""
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")          # NotGeoreferencedWarning des images simples
                ds = rasterio.open(path)
        except Exception:
            return None
        with ds:
            if ds.transform is None or ds.transform.is_identity:
                return None
            self.transform = ds.transform
            self._rio_crs = ds.crs
            if ds.crs:
                from pyproj import CRS
                epsg = ds.crs.to_epsg()
                self.crs = CRS.from_epsg(epsg) if epsg else CRS.from_wkt(ds.crs.to_wkt())
            return _to_bgr8(ds)

    def _setup_metric_frame(self, metric_crs=None):
        """Choisit le repère sol métrique (voir l'en-tête du module)."""
        if self.crs is None:
            print("[layer] géoréférencement sans CRS : coordonnées de la couche supposées en mètres, "
                  "pas de conversion lat/lon")
            if metric_crs is not None:
                print(f"[layer] ATTENTION : impossible de ramener cette couche dans le repère "
                      f"demandé ({metric_crs}) sans connaître son CRS")
            return
        from pyproj import CRS, Transformer
        if metric_crs is not None:
            target = CRS.from_user_input(metric_crs)
        elif self.crs.utm_zone is not None and self.crs.axis_info[0].unit_name in ("metre", "meter"):
            target = self.crs
        else:
            from pyproj.aoi import AreaOfInterest
            from pyproj.database import query_utm_crs_info
            x, y = _affine_apply(self.transform, self.w / 2, self.h / 2)
            lon, lat = Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(x, y)
            infos = query_utm_crs_info(datum_name="WGS 84",
                                       area_of_interest=AreaOfInterest(lon, lat, lon, lat))
            if not infos:
                raise ValueError(f"Pas de zone UTM pour lat={lat:.3f} lon={lon:.3f} : précisez metric_crs.")
            target = CRS.from_epsg(infos[0].code)
        self.metric_crs = target
        if target != self.crs:
            self._to_metric = Transformer.from_crs(self.crs, target, always_xy=True)
            self._from_metric = Transformer.from_crs(target, self.crs, always_xy=True)
            print(f"[layer] CRS de la couche : {self.crs.name} -> repère sol {target.name}")

    # ---------- propriétés ----------
    @property
    def georeferenced(self):
        return self.transform is not None

    @property
    def has_crs(self):
        """Vrai si on peut convertir le repère sol en lat/lon (géoréférencement + CRS connu)."""
        return self.transform is not None and self.metric_crs is not None

    def pixel_size(self):
        """(largeur, hauteur) au sol d'un pixel au centre de la couche, en mètres."""
        if self.transform is None:
            g = float(self.gsd_fallback)
            return g, g
        c = np.array([[self.w / 2, self.h / 2], [self.w / 2 + 1, self.h / 2], [self.w / 2, self.h / 2 + 1]])
        g = self.pixel_to_ground(c)
        return float(np.linalg.norm(g[1] - g[0])), float(np.linalg.norm(g[2] - g[0]))

    def gsd(self):
        """Pas au sol (m) d'une colonne à la suivante, au centre de la couche."""
        return self.pixel_size()[0]

    def pixel_aspect(self):
        """Hauteur / largeur au sol d'un pixel : 1 pour des pixels carrés. Sert à afficher sans
        déformation une couche en degrés, dont les pixels ne sont pas carrés au sol."""
        gx, gy = self.pixel_size()
        return gy / gx if gx > 0 else 1.0

    # ---------- conversions ----------
    def pixel_to_ground(self, colrow):
        cr = np.asarray(colrow, float).reshape(-1, 2)
        if self.transform is not None:
            xs, ys = _affine_apply(self.transform, cr[:, 0], cr[:, 1])
            xs, ys = np.asarray(xs, float), np.asarray(ys, float)
            if self._to_metric is not None:
                xs, ys = self._to_metric.transform(xs, ys)
            return np.column_stack([xs, ys])
        g = self.gsd_fallback
        return np.column_stack([cr[:, 0] * g, -cr[:, 1] * g])

    def ground_to_pixel(self, XY):
        XY = np.asarray(XY, float).reshape(-1, 2)
        if self.transform is not None:
            xs, ys = XY[:, 0], XY[:, 1]
            if self._from_metric is not None:
                xs, ys = self._from_metric.transform(xs, ys)
            cols, rows = _affine_apply(~self.transform, np.asarray(xs), np.asarray(ys))
            return np.column_stack([cols, rows])
        g = self.gsd_fallback
        return np.column_stack([XY[:, 0] / g, -XY[:, 1] / g])

    def latlon_to_ground(self, lat, lon):
        if not self.has_crs:
            raise ValueError("Pas de CRS : impossible de convertir lat/lon (couche non géoréférencée).")
        if self._ll_to_metric is None:
            from pyproj import Transformer
            self._ll_to_metric = Transformer.from_crs("EPSG:4326", self.metric_crs, always_xy=True)
        x, y = self._ll_to_metric.transform(lon, lat)
        return float(x), float(y)

    def lonlat_to_pixel(self, lonlat):
        """Points (N,2) en longitude/latitude WGS84 -> pixels de la couche (N,2)."""
        if not self.has_crs:
            raise ValueError("Pas de CRS : impossible de convertir lon/lat (couche non géoréférencée).")
        ll = np.asarray(lonlat, float).reshape(-1, 2)
        if self._ll_to_metric is None:
            from pyproj import Transformer
            self._ll_to_metric = Transformer.from_crs("EPSG:4326", self.metric_crs, always_xy=True)
        x, y = self._ll_to_metric.transform(ll[:, 0], ll[:, 1])
        return self.ground_to_pixel(np.column_stack([x, y]))

    def ground_to_latlon(self, X, Y):
        if not self.has_crs:
            raise ValueError("Pas de CRS : impossible de convertir en lat/lon.")
        if self._metric_to_ll is None:
            from pyproj import Transformer
            self._metric_to_ll = Transformer.from_crs(self.metric_crs, "EPSG:4326", always_xy=True)
        lon, lat = self._metric_to_ll.transform(X, Y)
        return float(lat), float(lon)

    # ---------- sortie géoréférencée ----------
    def write_geotiff(self, path, img_bgr, mask=None, origin=(0, 0)):
        """Écrit une image alignée sur la grille de la couche en GeoTIFF, dans le CRS natif de
        la couche : elle se superpose directement à la couche dans un SIG.
        origin = (col, row) du coin haut-gauche de l'image dans la couche ; mask (booléen) est
        écrit en canal alpha (transparent hors de la zone projetée)."""
        if not _HAS_RIO or self.transform is None:
            raise ValueError("Sortie GeoTIFF impossible : couche non géoréférencée ou rasterio absent.")
        from rasterio.enums import ColorInterp
        from rasterio.transform import Affine
        img_bgr = np.asarray(img_bgr)
        h, w = img_bgr.shape[:2]
        bands = [img_bgr[:, :, 2], img_bgr[:, :, 1], img_bgr[:, :, 0]]
        interp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue]
        if mask is not None:
            bands.append(np.where(mask, 255, 0).astype(np.uint8))
            interp.append(ColorInterp.alpha)
        t = self.transform
        x0, y0 = _affine_apply(t, origin[0], origin[1])              # coin haut-gauche de l'image
        profile = dict(driver="GTiff", width=w, height=h, count=len(bands), dtype="uint8",
                       crs=self._rio_crs, transform=Affine(t.a, t.b, x0, t.d, t.e, y0),
                       compress="deflate", predictor=2, photometric="RGB")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with rasterio.open(path, "w", **profile) as dst:
                for i, b in enumerate(bands, 1):
                    dst.write(b, i)
                dst.colorinterp = interp
