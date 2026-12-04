"""Tests sur données synthétiques : aucune image réelle n'est nécessaire.

Une couche géoréférencée de 600 x 500 px est fabriquée dans un dossier temporaire, une caméra
de paramètres connus y est posée, et on vérifie que chaque étape retrouve la vérité.
"""
import json
import os
import warnings

import cv2
import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
pytest.importorskip("pyproj")

from rasterio.transform import from_origin  # noqa: E402
from rasterio.warp import Resampling, calculate_default_transform, reproject  # noqa: E402

from cam2world import CameraModel, GeoLayer, SatImage, calib, gui  # noqa: E402
from cam2world import cli  # noqa: E402
from cam2world.model import R_to_ypr, ypr_to_R  # noqa: E402

W, H = 1200, 900            # image caméra
LW, LH = 600, 500           # couche de référence
RES = 4.63e-6               # degrés par pixel (environ 0,39 m x 0,51 m à 41° N)
LON0, LAT0 = 9.2500, 41.3400


def _texture(seed=0):
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (LH // 10, LW // 10, 3), dtype=np.uint8)
    return cv2.resize(small, (LW, LH), interpolation=cv2.INTER_CUBIC)


@pytest.fixture(scope="module")
def layer_path(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("layers") / "ref_4326.tif")
    img = _texture()
    with rasterio.open(path, "w", driver="GTiff", width=LW, height=LH, count=3, dtype="uint8",
                       crs="EPSG:4326", transform=from_origin(LON0, LAT0, RES, RES)) as ds:
        ds.write(np.moveaxis(img[:, :, ::-1], -1, 0))
    return path


def _warp(src_path, dst_crs, dst_path):
    with rasterio.open(src_path) as src:
        t, w, h = calculate_default_transform(src.crs, dst_crs, src.width, src.height, *src.bounds)
        prof = dict(driver="GTiff", width=w, height=h, count=3, dtype="uint8", crs=dst_crs, transform=t)
        with rasterio.open(dst_path, "w", **prof) as dst:
            for b in (1, 2, 3):
                reproject(rasterio.band(src, b), rasterio.band(dst, b), resampling=Resampling.bilinear)
    return dst_path


@pytest.fixture(scope="module")
def layer(layer_path):
    return GeoLayer(layer_path)


@pytest.fixture(scope="module")
def truth(layer):
    X, Y = layer.pixel_to_ground([[300, 470]])[0]
    return CameraModel(w=W, h=H, f=900, Xc=X, Yc=Y, Zc=20, yaw=3, pitch=-18, roll=1.0, k1=-0.12)


def _pairs(model, layer, n=30, noise=0.5, seed=1):
    rng = np.random.default_rng(seed)
    uv = np.column_stack([rng.uniform(40, W - 40, 40 * n), rng.uniform(H * 0.42, H - 20, 40 * n)])
    P, ok = model.image_to_ground(uv)
    px = layer.ground_to_pixel(P[:, :2])
    ok &= (px[:, 0] > 2) & (px[:, 0] < layer.w - 2) & (px[:, 1] > 2) & (px[:, 1] < layer.h - 2)
    uv, px = uv[ok][:n], px[ok][:n]
    assert len(uv) == n, "pas assez de points synthétiques dans la couche"
    return uv + rng.normal(0, noise, uv.shape), px


def _write_pairs(path, uv, px, layer_file, old_keys=False):
    kpx, kimg = ("sat_px", "sat_image") if old_keys else ("layer_px", "layer_image")
    with open(path, "w") as fh:
        json.dump({kimg: layer_file, "horizon": [],
                   "pairs": [{"cam": list(map(float, a)), kpx: list(map(float, b))}
                             for a, b in zip(uv, px)]}, fh)


# ---------------------------------------------------------------- géométrie
def test_rotations_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(200):
        y, p, r = rng.uniform(-180, 180), rng.uniform(-85, 85), rng.uniform(-89, 89)
        y2, p2, r2 = R_to_ypr(ypr_to_R(y, p, r))
        assert abs((y - y2 + 180) % 360 - 180) < 1e-9 and abs(p - p2) < 1e-9 and abs(r - r2) < 1e-9


def test_undistort_converges_and_flags_unreachable_pixels():
    m = CameraModel(w=6928, h=5196, f=6500, Xc=0, Yc=0, Zc=25, yaw=0, pitch=-12, roll=0, k1=-0.32)
    us, vs = np.meshgrid(np.linspace(0, 6927, 40), np.linspace(2700, 5195, 20))
    uv = np.column_stack([us.ravel(), vs.ravel()])
    P, ok = m.image_to_ground(uv)
    back, ok2 = m.project(P[ok])
    assert ok.sum() > 0.9 * len(uv)
    assert np.abs(back - uv[ok]).max() < 0.01          # 31 px avec les 5 itérations par défaut
    # distorsion trop forte pour atteindre les coins : ces pixels doivent être marqués invalides
    m2 = CameraModel(w=6928, h=5196, f=5000, Xc=0, Yc=0, Zc=25, yaw=0, pitch=-12, roll=0, k1=-0.25)
    _, ok = m2.image_to_ground([[0.0, 5195.0], [3464.0, 4000.0]])
    assert not ok[0] and ok[1]


# ---------------------------------------------------------------- couche
def test_pixel_ground_are_exact_inverses(layer):
    px = np.array([[0, 0], [12.25, 480.5], [599, 499], [300.5, 250.5]], float)
    assert np.abs(layer.ground_to_pixel(layer.pixel_to_ground(px)) - px).max() < 1e-6
    assert SatImage is GeoLayer                         # ancien nom conservé


@pytest.mark.parametrize("crs", ["EPSG:32632", "EPSG:3857", "EPSG:2154", "EPSG:2229"])
def test_ground_frame_is_metric_whatever_the_projection(layer_path, tmp_path, crs):
    """Web Mercator donnait +33 % et un CRS en pieds x3,3 ; tout doit être en vrais mètres."""
    from pyproj import Geod
    lyr = GeoLayer(_warp(layer_path, crs, str(tmp_path / "warped.tif")))
    a, b = (41.3392, 9.2508), (41.3384, 9.2522)
    true = Geod(ellps="WGS84").inv(a[1], a[0], b[1], b[0])[2]
    d = np.linalg.norm(np.array(lyr.latlon_to_ground(*b)) - np.array(lyr.latlon_to_ground(*a)))
    assert abs(d / true - 1) < 1e-3
    assert lyr.metric_crs.to_epsg() == 32632
    gx, gy = lyr.pixel_size()
    assert 0.2 < gx < 1.0 and 0.2 < gy < 1.0


def test_other_georeferenced_formats_and_plain_images(layer_path, tmp_path):
    utm = _warp(layer_path, "EPSG:32632", str(tmp_path / "utm.tif"))
    with rasterio.open(utm) as src:
        png = str(tmp_path / "world.png")
        with rasterio.open(png, "w", driver="PNG", width=src.width, height=src.height, count=3,
                           dtype="uint8", crs=src.crs, transform=src.transform) as dst:
            dst.write(src.read())
    ref, lyr = GeoLayer(utm), GeoLayer(png)             # PNG + géoréférencement annexe
    assert lyr.georeferenced and lyr.has_crs
    assert np.allclose(lyr.pixel_to_ground([[10, 20]]), ref.pixel_to_ground([[10, 20]]))
    plain = str(tmp_path / "plain.png")
    cv2.imwrite(plain, _texture())
    with pytest.raises(ValueError):
        GeoLayer(plain)                                 # ni géoréférencement ni gsd
    loc = GeoLayer(plain, gsd=0.5)
    assert not loc.georeferenced and not loc.has_crs
    assert np.allclose(loc.pixel_to_ground([[10, 20]]), [[5.0, -10.0]])
    with pytest.raises(FileNotFoundError):
        GeoLayer(str(tmp_path / "absent.tif"))


def test_single_band_16bit_layer_is_displayable(layer_path, tmp_path):
    path = str(tmp_path / "dem.tif")
    with rasterio.open(layer_path) as src:
        prof = src.profile
        prof.update(count=1, dtype="uint16")
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(src.read(1).astype("uint16") * 200, 1)
    lyr = GeoLayer(path)
    assert lyr.img.dtype == np.uint8 and lyr.img.shape == (LH, LW, 3) and lyr.img.std() > 5


# ---------------------------------------------------------------- calibration
def test_calibration_recovers_the_true_camera(layer, truth):
    uv, px = _pairs(truth, layer)
    m, inl, _ = calib.fit(layer.pixel_to_ground(px), uv, W, H, verbose=-1)
    assert inl.sum() >= 26
    assert np.hypot(m.Xc - truth.Xc, m.Yc - truth.Yc) < 0.5       # pas de biais d'un demi-pixel
    assert abs(m.Zc - truth.Zc) < 0.5 and abs(m.f - truth.f) < 25
    assert abs(m.yaw - truth.yaw) < 0.3 and abs(m.pitch - truth.pitch) < 0.3


def test_cross_validation_with_shared_position(layer, truth):
    """Avec la position partagée par caméra, le site testé doit ré-estimer sa position."""
    sites = []
    for i, (dy, dp) in enumerate([(0, 0), (0.4, 0.2), (-0.3, -0.3), (0.8, -0.1)]):
        m = truth.with_vector(["yaw", "pitch"], [truth.yaw + dy, truth.pitch + dp])
        uv, px = _pairs(m, layer, seed=10 + i)
        sites.append(dict(ground=layer.pixel_to_ground(px), uv=uv, horizon=None, priors={}, z_plane=0.0))
    kw = dict(free_intr=["f", "k1"], free_pose=["yaw", "pitch", "roll"],
              free_group=["Xc", "Yc", "Zc"], groups=[0, 0, 0, 0])
    cv = calib.cross_validate_sites(sites, W, H, **kw)
    assert max(e_px for e_px, _, _ in cv) < 3.0          # 26 à 155 px avant correction


# ---------------------------------------------------------------- un modèle, plusieurs couches
def test_model_is_reusable_on_a_layer_in_another_projection(layer, layer_path, truth, tmp_path):
    wm = _warp(layer_path, "EPSG:3857", str(tmp_path / "webmerc.tif"))
    other = GeoLayer(wm, metric_crs=layer.metric_crs.to_epsg())
    P, ok = truth.image_to_ground([[600.0, 700.0], [200.0, 500.0]])
    assert ok.all()
    ll_a = [layer.ground_to_latlon(x, y) for x, y in P[:, :2]]
    ll_b = [other.ground_to_latlon(x, y) for x, y in P[:, :2]]
    assert np.allclose(ll_a, ll_b, atol=1e-9)
    back = other.pixel_to_ground(other.ground_to_pixel(P[:, :2]))
    assert np.abs(back - P[:, :2]).max() < 1e-3


def test_ortho_geotiff_is_aligned_with_the_layer(layer, truth, tmp_path):
    cam = cv2.resize(_texture(3), (W, H))
    roi = (100, 150, 500, 480)
    ortho, mask, overlay = gui.ortho_warp(cam, truth, layer, roi=roi, block_px=20_000)
    assert ortho.shape == (330, 400, 3) and mask.any() and not mask.all()
    whole, mask2, _ = gui.ortho_warp(cam, truth, layer, roi=roi)            # un seul bloc
    assert np.array_equal(ortho, whole) and np.array_equal(mask, mask2)
    # le pixel (c, r) de l'ortho montre le pixel caméra où se projette le centre du pixel couche
    r, c = np.argwhere(mask)[len(np.argwhere(mask)) // 2]
    uv, _ = truth.project_xy(layer.pixel_to_ground([[roi[0] + c + 0.5, roi[1] + r + 0.5]]))
    expect = cv2.remap(cam, np.float32([[uv[0, 0]]]), np.float32([[uv[0, 1]]]), cv2.INTER_LINEAR)[0, 0]
    assert np.abs(ortho[r, c].astype(int) - expect.astype(int)).max() <= 1
    out = str(tmp_path / "ortho.tif")
    layer.write_geotiff(out, ortho, mask=mask, origin=roi[:2])
    with rasterio.open(out) as ds, rasterio.open(layer.path) as ref:
        assert ds.crs == ref.crs and ds.count == 4
        t = ref.transform
        corner = (t.a * roi[0] + t.b * roi[1] + t.c, t.d * roi[0] + t.e * roi[1] + t.f)
        assert np.allclose((ds.transform.c, ds.transform.f), corner)
        assert np.allclose(ds.res, ref.res)
        assert np.array_equal(ds.read(4) > 0, mask)


# ---------------------------------------------------------------- fichiers et ligne de commande
def test_old_pairs_files_are_still_read(layer, truth, tmp_path):
    uv, px = _pairs(truth, layer, n=8)
    old, new = str(tmp_path / "old_pairs.json"), str(tmp_path / "new_pairs.json")
    _write_pairs(old, uv, px, layer.path, old_keys=True)
    uv2, px2, meta = gui.load_pairs(old)
    assert np.allclose(px2, px) and meta["layer_image"] == layer.path and "sat_image" not in meta
    gui.save_pairs(new, uv2, px2, {"layer_image": meta["layer_image"]})
    assert "layer_px" in json.load(open(new))["pairs"][0]
    assert np.allclose(gui.load_pairs(new)[1], px)


def test_cli_calib_map_ortho_and_position_priors(layer, layer_path, truth, tmp_path, capsys):
    cam = str(tmp_path / "cam.jpg")
    cv2.imwrite(cam, cv2.resize(_texture(5), (W, H)))
    pairs, model = str(tmp_path / "cam_pairs.json"), str(tmp_path / "cam.json")
    uv, px = _pairs(truth, layer)
    _write_pairs(pairs, uv, px, layer_path, old_keys=True)
    lat, lon = layer.ground_to_latlon(truth.Xc, truth.Yc)
    base = ["calib", "--cam", cam, "--pairs", pairs, "--out", model]

    # lat,lon passé à --prior-pos (qui attend des pixels) : refusé avec un message clair
    with pytest.raises(SystemExit) as e:
        cli.main(base + ["--sat", layer_path, "--prior-pos", f"{lat:.6f},{lon:.6f}"])
    assert "--prior-latlon" in str(e.value)

    cli.main(base + ["--layer", layer_path, "--prior-latlon", f"{lat:.6f},{lon:.6f}"])
    d = json.load(open(model))
    assert d["crs_xy_epsg"] == 32632
    assert np.hypot(d["Xc"] - truth.Xc, d["Yc"] - truth.Yc) < 0.5
    assert abs(d["lat"] - lat) < 1e-5 and abs(d["lon"] - lon) < 1e-5

    # le modèle sert tel quel sur une couche dans une autre projection
    wm = _warp(layer_path, "EPSG:3857", str(tmp_path / "webmerc.tif"))
    capsys.readouterr()
    cli.main(["map", "--layer", layer_path, "--model", model, "--uv", "600,700"])
    a = capsys.readouterr().out.split("lat=")[1]
    cli.main(["map", "--layer", wm, "--model", model, "--uv", "600,700"])
    b = capsys.readouterr().out.split("lat=")[1]
    assert a == b

    out = tmp_path / "nouveau_dossier" / "ortho.tif"
    cli.main(["ortho", "--cam", cam, "--layer", layer_path, "--model", model, "--out", str(out)])
    assert out.exists() and (out.parent / "ortho_ortho_only.tif").exists()
    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 4326 and (ds.width, ds.height) == (LW, LH)
    cli.main(["ortho", "--cam", cam, "--layer", layer_path, "--model", model,
              "--out", str(tmp_path / "sans_extension"), "--roi", "100,150,500,480"])
    assert (tmp_path / "sans_extension.png").exists()


# ---------------------------------------------------------------- interface tkinter (logique)
def _picker(pairs, horizon=()):
    pytest.importorskip("tkinter")
    pytest.importorskip("PIL.ImageTk")
    from cam2world.gui_tk import TkPairPicker

    class _Widget:
        w, h = W, H

        def __getattr__(self, name):
            return lambda *a, **k: None

    p = object.__new__(TkPairPicker)                    # pas de fenêtre : on teste la logique
    p.pairs = [(tuple(map(float, a)), tuple(map(float, b))) for a, b in pairs]
    p.horizon = [tuple(map(float, h)) for h in horizon]
    p.horizon_mode = p.adjust_mode = False
    p.pending = p.pred = p.model = None
    p._grab, p._grab_orig, p._orig, p._drag_base = None, [], None, None
    p.adj = dict(tx=0.0, ty=0.0, rot=0.0, scale=1.0)
    p.z_plane = 0.0
    p.hz_btn = p.adj_btn = p.cv_cam = _Widget()
    p.refresh = lambda: None
    return p


def test_block_adjust_keeps_pairs_added_and_points_edited_in_between():
    p = _picker([((100, 100), (10, 10)), ((200, 100), (20, 10))], horizon=[(50, 40)])
    p.toggle_adjust(); p._nudge(5, 0); p.toggle_adjust()
    p.click_cam(None, 400.0, 300.0); p.click_layer(None, 40.0, 30.0)       # paire ajoutée
    p.pairs[1] = ((250.0, 130.0), p.pairs[1][1])                          # point retouché
    p.toggle_adjust(); p._nudge(1, 0); p.toggle_adjust()
    assert [a for a, _ in p.pairs] == [(106.0, 100.0), (251.0, 130.0), (401.0, 300.0)]
    assert p.horizon == [(56.0, 40.0)]


# ---------------------------------------------------------------- téléchargement de couches (WMS)
PHOTO, BDORTHO = "ORTHOIMAGERY.ORTHOPHOTOS", "ORTHOIMAGERY.ORTHOPHOTOS.BDORTHO"
Y2019, Y2005, Y2021 = "ORTHOIMAGERY.ORTHOPHOTOS2019", "ORTHOIMAGERY.ORTHOPHOTOS2005", "ORTHOIMAGERY.ORTHOPHOTOS2021"
IRC, PLEIADES = "ORTHOIMAGERY.ORTHOPHOTOS.IRC.2019", "ORTHOIMAGERY.ORTHO-SAT.PLEIADES.2022"
MNS = "IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
MNS_SHADOW = "IGNF_LIDAR-HD_MNS_ELEVATION.ELEVATIONGRIDCOVERAGE.SHADOW"
# nom -> (styles déclarés, CRS natif, MinScaleDenominator, emprise géographique)
WMS_LAYERS = {
    PHOTO: (["normal"], "EPSG:3857", 1066.36, None),
    BDORTHO: (["normal"], "EPSG:3857", 2132.73, None),
    Y2005: (["normal"], "EPSG:3857", 2132.73, None),
    Y2019: (["BDORTHOHISTORIQUE", "normal"], "EPSG:3857", 2132.73, None),
    Y2021: (["normal"], "EPSG:3857", 2132.73, (55.2, -21.4, 55.9, -20.8)),        # La Réunion
    IRC: (["normal"], "EPSG:3857", 1066.36, None),
    PLEIADES: (["normal"], "EPSG:3857", 2132.73, None),
    MNS: ([], "EPSG:2154", 1785.71, None),
    MNS_SHADOW: (["estompage"], "EPSG:3857", 2132.73, None),
    "PLAN.IGN": (["normal"], "EPSG:3857", 1066.36, None),
}


@pytest.fixture()
def wms(layer_path, tmp_path, monkeypatch):
    """Faux service WMS local, strict comme un vrai : style et projection doivent être ceux
    que la couche déclare, sinon la requête est refusée avec un message XML."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from urllib.parse import parse_qs, urlparse

    from rasterio.io import MemoryFile
    from rasterio.transform import from_bounds

    # relief synthétique : un « caillou » de 12 m au milieu d'une mer plate, un coin sans donnée
    elev_path = str(tmp_path / "elev.tif")
    yy, xx = np.mgrid[0:LH, 0:LW]
    z = (12 * np.exp(-((xx - 300) ** 2 + (yy - 250) ** 2) / (2 * 60.0 ** 2))).astype("float32")
    z[:40, :40] = -99999
    with rasterio.open(layer_path) as src:
        prof = src.profile
    prof.update(count=1, dtype="float32", nodata=-99999)
    with rasterio.open(elev_path, "w", **prof) as dst:
        dst.write(z, 1)
    requests = []

    def capabilities_xml():
        ns = "http://www.opengis.net/wms"
        out = [f"<WMS_Capabilities xmlns='{ns}' version='1.3.0'><Capability><Layer><Title>racine</Title>",
               "<CRS>EPSG:4326</CRS><CRS>EPSG:3857</CRS><CRS>EPSG:32632</CRS><CRS>EPSG:2154</CRS>"]
        for name, (styles, native, scale, geo) in WMS_LAYERS.items():
            w, s_, e, n = geo or (-180, -80, 180, 80)
            out.append(f"<Layer queryable='1'><Name>{name}</Name><Title>titre de {name}</Title><CRS>{native}</CRS>"
                       f"<EX_GeographicBoundingBox><westBoundLongitude>{w}</westBoundLongitude>"
                       f"<eastBoundLongitude>{e}</eastBoundLongitude><southBoundLatitude>{s_}</southBoundLatitude>"
                       f"<northBoundLatitude>{n}</northBoundLatitude></EX_GeographicBoundingBox>"
                       + "".join(f"<Style><Name>{st}</Name><Title>{st}</Title></Style>" for st in styles)
                       + f"<MinScaleDenominator>{scale}</MinScaleDenominator></Layer>")
        return "".join(out + ["</Layer></Capability></WMS_Capabilities>"]).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, ctype, body):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _refuse(self, code, text):
            xml = f"<?xml version='1.0'?><ServiceExceptionReport><ServiceException>{text}</ServiceException></ServiceExceptionReport>"
            self._send(code, "text/xml", xml.encode())

        def do_GET(self):
            q = {k.upper(): v[0] for k, v in parse_qs(urlparse(self.path).query, keep_blank_values=True).items()}
            requests.append(q)
            if q.get("REQUEST") == "GetCapabilities":
                return self._send(200, "text/xml", capabilities_xml())
            name = q["LAYERS"]
            if name not in WMS_LAYERS:
                return self._refuse(400, f"Layer {name} unknown")
            styles = WMS_LAYERS[name][0]
            if q["STYLES"] != (styles[-1] if styles else ""):       # un seul style accepté : le dernier déclaré
                return self._refuse(400, f"Style {q['STYLES']!r} unknown for layer")
            if name == PLEIADES:
                return self._refuse(403, "Access denied")
            if name == MNS and q["CRS"] != "EPSG:2154":
                return self._refuse(400, "CRS not available for this layer")
            w, h = int(q["WIDTH"]), int(q["HEIGHT"])
            if w > 5010 or h > 5010:
                return self._refuse(400, "image too large")
            dst_t = from_bounds(*[float(v) for v in q["BBOX"].split(",")], w, h)
            if name == MNS:
                out = np.full((1, h, w), -99999, np.float32)
                with rasterio.open(elev_path) as src:
                    reproject(rasterio.band(src, 1), out[0], dst_transform=dst_t, dst_crs=q["CRS"],
                              dst_nodata=-99999, resampling=Resampling.nearest)
            else:
                out = np.zeros((3, h, w), np.uint8)
                with rasterio.open(layer_path) as src:
                    for b in (1, 2, 3):
                        reproject(rasterio.band(src, b), out[b - 1], dst_transform=dst_t, dst_crs=q["CRS"],
                                  resampling=Resampling.nearest)
                if name == Y2005:
                    out[:] = 255                                    # année sans prise de vue ici
                elif name == Y2019:
                    out = 255 - out                                 # une autre prise de vue
                elif name == IRC:
                    out = np.ascontiguousarray(out[::-1])           # autres canaux
                elif name == MNS_SHADOW:
                    out = out[:1]                                   # image en niveaux de gris
            driver = "JPEG" if q["FORMAT"] == "image/jpeg" else "GTiff"
            with warnings.catch_warnings(), MemoryFile() as mem:
                warnings.simplefilter("ignore")                     # image sans géoréférencement : voulu
                with mem.open(driver=driver, width=w, height=h, count=out.shape[0], dtype=out.dtype.name) as ds:
                    ds.write(out)
                return self._send(200, q["FORMAT"], mem.read())

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for var in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(var, "127.0.0.1,localhost")
    yield f"http://127.0.0.1:{server.server_port}/wms-r", requests
    server.shutdown()


def test_fetch_assembles_tiles_into_a_georeferenced_layer(wms, layer, layer_path, tmp_path, monkeypatch, capsys):
    from cam2world import fetch as ft
    url, requests = wms
    monkeypatch.setattr(ft, "MAX_TILE", 150)                      # force plusieurs dalles
    out = str(tmp_path / "zone" / "ortho.tif")
    cli.main(["fetch", "--like", layer_path, "--out", out, "--res", "0.5", "--url", url])
    tiles = [q for q in requests if q.get("REQUEST") == "GetMap" and int(q["WIDTH"]) <= 150]
    assert len(tiles) > 4
    # style lu dans la description du service, projection UTM, couche par défaut = photos aériennes
    assert all(q["CRS"] == "EPSG:32632" and q["STYLES"] == "normal" and q["LAYERS"] == PHOTO for q in tiles)

    with rasterio.open(out) as ds:
        assert ds.crs.to_epsg() == 32632 and ds.count == 3 and np.allclose(ds.res, 0.5)
        got, t = ds.read(), ds.transform
        assert (t.c / 0.5).is_integer() and (t.f / 0.5).is_integer()      # grille calée sur la résolution
        # l'assemblage doit être identique à la même zone rendue d'un seul bloc
        whole = np.zeros_like(got)
        with rasterio.open(layer_path) as src:
            for b in (1, 2, 3):
                reproject(rasterio.band(src, b), whole[b - 1], dst_transform=t, dst_crs=ds.crs,
                          resampling=Resampling.nearest)
        # (GDAL approche la reprojection par morceaux : quelques pixels de bord de maille peuvent
        # différer entre un rendu par dalles et un rendu d'un bloc ; un décalage d'un pixel dans
        # l'assemblage, lui, ferait différer presque toute l'image)
        differ = lambda a, b: (a != b).any(axis=0).mean()         # noqa: E731
        assert differ(got, whole) < 0.005
        assert differ(np.roll(got, 1, axis=2), whole) > 0.5 and differ(np.roll(got, 1, axis=1), whole) > 0.5
        assert ds.tags()["WMS_LAYER"] == PHOTO
    assert not (tmp_path / "zone" / "ortho.tif.partiel").exists()

    # la couche téléchargée couvre l'emprise demandée et se cale sur l'ancienne
    new = GeoLayer(out)
    corners = new.ground_to_pixel(layer.pixel_to_ground([[0, 0], [LW, LH]]))
    assert corners.min() >= -1 and corners[1, 0] <= new.w + 1 and corners[1, 1] <= new.h + 1
    g = layer.pixel_to_ground([[300.5, 250.5]])
    assert np.abs(new.pixel_to_ground(new.ground_to_pixel(g)) - g).max() < 1e-6

    # --center / --size et format JPEG
    lat, lon = layer.ground_to_latlon(*g[0])
    out2 = str(tmp_path / "centre.tif")
    cli.main(["fetch", "--center", f"{lat},{lon}", "--size", "100,60", "--out", out2, "--res", "0.5",
              "--url", url, "--format", "image/jpeg"])
    with rasterio.open(out2) as ds:
        assert 200 <= ds.width <= 203 and 120 <= ds.height <= 123     # au moins la zone demandée

    # couche inconnue : message clair avec les noms proches, sans rien télécharger
    with pytest.raises(SystemExit) as e:
        cli.main(["fetch", "--like", layer_path, "--out", str(tmp_path / "x.tif"), "--url", url,
                  "--wms-layer", "ORTHOIMAGERY.ORTHOPHOTO"])
    assert "n'a pas de couche" in str(e.value) and PHOTO in str(e.value)
    assert not (tmp_path / "x.tif").exists()
    capsys.readouterr()
    cli.main(["fetch", "--list", "pleiades", "--url", url])
    assert capsys.readouterr().out.split() == [PLEIADES]


def test_fetch_all_sorts_layers_and_downloads_the_useful_ones(wms, layer_path, tmp_path, capsys):
    url, requests = wms
    out = tmp_path / "lavezzi"
    cli.main(["fetch", "--like", layer_path, "--all", "photos,pleiades,lidar", "--out-dir", str(out),
              "--res", "0.5", "--url", url])
    report = capsys.readouterr().out
    asked = {q["LAYERS"] for q in requests if q.get("REQUEST") == "GetMap"}
    assert IRC not in asked and "PLAN.IGN" not in asked           # hors sélection
    assert Y2021 not in asked                                     # emprise ailleurs : même pas d'aperçu

    files = sorted(f.name for f in out.glob("*.tif"))
    assert files == [MNS + ".tif", MNS + "_ombrage.tif", MNS_SHADOW + ".tif", PHOTO + ".tif", Y2019 + ".tif"]
    assert f"même image que {PHOTO}" in report                    # BDORTHO : doublon, non téléchargé
    assert "Access denied" in report                              # Pléiades : refus du service rapporté
    assert "2 couche(s) sans image sur la zone" in report or "1 couche(s) sans image" in report
    assert (out / "apercu.jpg").exists() and len(list((out / "apercus").glob("*.jpg"))) == 4

    # résolution : jamais plus fine que la résolution native annoncée (2132.73 -> ~0,45 m à cette latitude)
    with rasterio.open(out / (PHOTO + ".tif")) as ds:
        assert np.allclose(ds.res, 0.5) and ds.crs.to_epsg() == 32632
    with rasterio.open(out / (Y2019 + ".tif")) as ds:
        assert np.allclose(ds.res, 0.5)
    # style non « normal » trouvé dans la description du service
    assert {q["STYLES"] for q in requests if q.get("LAYERS") == MNS_SHADOW} >= {"estompage"}

    # altitudes : le service ne les sert qu'en Lambert-93 -> repli automatique, float32 + ombrage
    with rasterio.open(out / (MNS + ".tif")) as ds:
        assert ds.crs.to_epsg() == 2154 and ds.dtypes[0] == "float32" and ds.nodata == -99999
        z = ds.read(1)
        assert 11 < z.max() <= 12 and (z == -99999).any()
    shade = GeoLayer(str(out / (MNS + "_ombrage.tif")))
    assert shade.has_crs and shade.metric_crs.to_epsg() == 32632 and shade.img.std() > 3
    photo = GeoLayer(str(out / (PHOTO + ".tif")))
    g = photo.pixel_to_ground([[200, 200]])
    assert np.abs(shade.pixel_to_ground(shade.ground_to_pixel(g)) - g).max() < 1e-3   # même repère sol

    # relance : rien n'est retéléchargé ; --preview-only n'écrit aucun GeoTIFF
    n = len(requests)
    cli.main(["fetch", "--like", layer_path, "--all", "photos", "--out-dir", str(out), "--res", "0.5", "--url", url])
    assert "existe déjà" in capsys.readouterr().out
    assert all(int(q["WIDTH"]) <= 768 and int(q["HEIGHT"]) <= 768 for q in requests[n:] if q.get("REQUEST") == "GetMap")
    cli.main(["fetch", "--like", layer_path, "--all", "--preview-only", "--out-dir", str(tmp_path / "vue"), "--url", url])
    assert not list((tmp_path / "vue").glob("*.tif")) and (tmp_path / "vue" / "apercu.jpg").exists()


def test_fetch_native_grid_and_resolution_filter(wms, layer, layer_path, tmp_path, capsys):
    """« Très précis » : seulement le 20 cm, sur la grille d'origine de chaque couche."""
    from cam2world import fetch as ft
    url, requests = wms
    out = tmp_path / "precis"
    cli.main(["fetch", "--like", layer_path, "--all", "photos,irc,lidar", "--native", "--native-max", "0.25",
              "--out-dir", str(out), "--url", url])
    report = capsys.readouterr().out
    assert {f.name for f in out.glob("*.tif")} == {PHOTO + ".tif", IRC + ".tif", MNS + ".tif", MNS + "_ombrage.tif"}
    for coarse in (BDORTHO, Y2019, MNS_SHADOW):                     # annoncées à ~0,45 m : écartées
        assert any("trop grossière" in line and coarse + " " in line for line in report.splitlines())

    # photo : pyramide Web Mercator au niveau 19, grille calée sur celle du service
    step = ft.MERC_RES0 / 2 ** 19
    assert {q["CRS"] for q in requests if q.get("LAYERS") == PHOTO} == {"EPSG:3857"}
    with rasterio.open(out / (PHOTO + ".tif")) as ds:
        t = ds.transform
        assert ds.crs.to_epsg() == 3857 and np.allclose(ds.res, step)
        for v in ((t.c + ft.MERC_ORIGIN) / step, (ft.MERC_ORIGIN - t.f) / step):
            assert abs(v - round(v)) < 1e-6
    photo = GeoLayer(str(out / (PHOTO + ".tif")))
    gx, gy = photo.pixel_size()
    assert abs(gx - 0.224) < 0.005 and abs(gy - 0.224) < 0.005      # ~22 cm au sol à cette latitude
    lat, lon = layer.ground_to_latlon(*layer.pixel_to_ground([[300.5, 250.5]])[0])
    c, r = photo.ground_to_pixel([photo.latlon_to_ground(lat, lon)])[0]
    assert 0 < c < photo.w and 0 < r < photo.h
    assert np.allclose(photo.ground_to_latlon(*photo.pixel_to_ground([[c, r]])[0]), (lat, lon), atol=1e-9)

    # altitudes : Lambert-93 natif au pas de 50 cm, calé sur des demi-mètres ronds
    with rasterio.open(out / (MNS + ".tif")) as ds:
        assert ds.crs.to_epsg() == 2154 and np.allclose(ds.res, 0.5)
        assert (ds.transform.c / 0.5).is_integer() and (ds.transform.f / 0.5).is_integer()

    # sélection par défaut : plus de satellite
    n = len(requests)
    cli.main(["fetch", "--like", layer_path, "--all", "--preview-only", "--out-dir", str(tmp_path / "v"), "--url", url])
    assert PLEIADES not in {q.get("LAYERS") for q in requests[n:]}


def test_hillshade_and_native_resolution():
    from cam2world import fetch as ft
    yy, xx = np.mgrid[0:50, 0:50].astype("float32")
    toward_nw = ft.hillshade(xx + yy, 1.0)          # descend vers le nord-ouest : face au soleil
    toward_se = ft.hillshade(-(xx + yy), 1.0)       # descend vers le sud-est : à l'ombre
    flat = ft.hillshade(np.zeros((50, 50), "float32"), 1.0)
    assert toward_nw.mean() > flat.mean() > toward_se.mean()
    z = np.zeros((20, 20), "float32"); z[:5] = -99999
    assert (ft.hillshade(z, 1.0)[:5] == 0).all()
    info = ft.LayerInfo("x", min_scale=1066.36, native_crs="EPSG:3857")
    assert abs(ft.native_res(info, 41.34) - 0.224) < 0.005
    assert abs(ft.native_res(ft.LayerInfo("y", min_scale=1785.71, native_crs="EPSG:2154"), 41.34) - 0.5) < 0.005


def test_relayer_keeps_points_at_the_same_place_on_the_ground(layer, layer_path, truth, tmp_path):
    new_path = _warp(layer_path, "EPSG:32632", str(tmp_path / "new.tif"))
    uv, px = _pairs(truth, layer, n=10)
    src = str(tmp_path / "cam_pairs.json")
    _write_pairs(src, uv, px, layer_path, old_keys=True)
    cli.main(["relayer", "--pairs", src, "--from", layer_path, "--to", new_path, "--out-dir", str(tmp_path / "conv")])
    uv2, px2, meta = gui.load_pairs(str(tmp_path / "conv" / "cam_pairs.json"))
    new = GeoLayer(new_path)
    assert np.allclose(uv2, uv) and not np.allclose(px2, px)
    assert np.abs(new.pixel_to_ground(px2) - layer.pixel_to_ground(px)).max() < 1e-3
    assert meta["layer_image"].endswith("new.tif")
    with pytest.raises(SystemExit):                                # jamais d'écrasement du fichier d'origine
        cli.main(["relayer", "--pairs", src, "--from", layer_path, "--to", new_path, "--out", src])


# ---------------------------------------------------------------- zone et projet : dossier d'images + polygone
def _zone_lonlat(layer):
    """Un pentagone devant la caméra (25 à 85 m), avec un trou, en lon/lat."""
    def ll(pts):
        return [list(layer.ground_to_latlon(*g))[::-1] for g in layer.pixel_to_ground(pts)]
    return ll([[240, 420], [360, 420], [380, 340], [300, 290], [225, 345]]), ll([[290, 380], [315, 380], [315, 355], [290, 355]])


def _write_zone(path, layer, crs=None):
    ext, hole = _zone_lonlat(layer)
    doc = {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [ext + ext[:1], hole + hole[:1]]}}]}
    if crs:                                             # export à la QGIS : autre projection, déclarée
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        geom = doc["features"][0]["geometry"]
        geom["coordinates"] = [[list(tr.transform(x, y)) + [0.0] for x, y in ring] for ring in geom["coordinates"]]
        doc["crs"] = {"type": "name", "properties": {"name": "urn:ogc:def:crs:" + crs.replace(":", "::")}}
    with open(path, "w") as fh:
        json.dump(doc, fh)
    return str(path)


def _photo_folder(folder):
    """Trois vues d'une même scène texturée (la caméra a bougé de quelques pixels), une image
    d'une autre taille et un fichier qui n'est pas une image."""
    folder.mkdir()
    rng = np.random.default_rng(7)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 1.2)
    for _ in range(80):
        x, y = int(rng.integers(0, W - 60)), int(rng.integers(0, H - 60))
        cv2.rectangle(scene, (x, y), (x + int(rng.integers(15, 60)), y + int(rng.integers(15, 60))),
                      [int(v) for v in rng.integers(0, 255, 3)], -1)
    shifts = {"vue_001.jpg": (0, 0), "vue_002.jpg": (7, -4), "vue_003.jpg": (-9, 5)}
    for name, (dx, dy) in shifts.items():
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        cv2.imwrite(str(folder / name), cv2.warpAffine(scene, M, (W, H), borderMode=cv2.BORDER_REFLECT),
                    [cv2.IMWRITE_JPEG_QUALITY, 96])
    cv2.imwrite(str(folder / "autre_camera.jpg"), scene[:480, :640])
    (folder / "notes.txt").write_text("pas une image")
    return shifts


def test_zone_files(layer, tmp_path):
    from cam2world.zone import Zone, ZoneError
    a = Zone.load(_write_zone(tmp_path / "zone.geojson", layer))
    b = Zone.load(_write_zone(tmp_path / "zone_l93.geojson", layer, crs="EPSG:2154"))
    assert np.allclose(a.bbox, b.bbox, atol=1e-7)                 # reprojection du CRS déclaré
    w, h = a.size_m()
    assert 40 < w < 80 and 50 < h < 80
    roi, mask = a.layer_mask(layer)
    assert roi == (225, 290, 380, 420) and mask.shape == (130, 155)
    assert mask[100, 50] and not mask[2, 2]                       # dedans / coin hors du pentagone
    assert not mask[365 - 290, 300 - 225]                         # dans le trou
    a.save(str(tmp_path / "copie.geojson"))
    assert np.allclose(Zone.load(str(tmp_path / "copie.geojson")).layer_mask(layer)[1], mask)

    (tmp_path / "points.geojson").write_text(json.dumps({"type": "Point", "coordinates": [9.25, 41.34]}))
    with pytest.raises(ZoneError, match="aucun polygone"):
        Zone.load(str(tmp_path / "points.geojson"))
    (tmp_path / "metres.geojson").write_text(json.dumps(
        {"type": "Polygon", "coordinates": [[[521000, 4576000], [521100, 4576000], [521100, 4576100], [521000, 4576000]]]}))
    with pytest.raises(ZoneError, match="WGS84"):
        Zone.load(str(tmp_path / "metres.geojson"))
    with pytest.raises(ZoneError, match="introuvable"):
        Zone.load(str(tmp_path / "absent.geojson"))


def test_project_from_a_folder_of_images_and_a_zone_polygon(layer, layer_path, truth, tmp_path, capsys):
    """Le cas d'usage générique, de bout en bout : init, (pointage), calib, apply, status."""
    from cam2world.project import Project
    shifts = _photo_folder(tmp_path / "photos")
    zone = _write_zone(tmp_path / "ma_zone.geojson", layer)
    root = str(tmp_path / "projet")

    cli.main(["init", "--images", str(tmp_path / "photos"), "--zone", zone, "--project", root, "--layer", layer_path])
    out = capsys.readouterr().out
    assert "3 image(s) de 1200x900" in out and "1 image(s) d'une autre taille" in out
    proj = Project.load(root)
    assert os.path.basename(proj.ref_image) == "vue_001.jpg" and proj.layer == layer_path
    assert os.path.exists(proj.zone)
    cli.main(["status", "--project", root])
    assert f"cam2world pick --project {root}" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="pas encore calibré"):
        cli.main(["apply", "--project", root])

    # le pointage est interactif : on écrit ici le fichier que `pick --project` aurait produit
    uv, px = _pairs(truth, layer)
    _write_pairs(proj.pairs, uv, px, layer_path)
    cli.main(["calib", "--project", root])
    assert os.path.exists(proj.model) and os.path.exists(proj.figure)
    assert f"cam2world apply --project {root}" in capsys.readouterr().out

    cli.main(["apply", "--project", root])
    report = capsys.readouterr().out
    assert "3 image(s) projetée(s)" in report and "autre_camera" not in report.split("[apply] projection")[1]
    ref_model = json.load(open(proj.model))
    with rasterio.open(layer_path) as ref_ds:
        ref_crs, ref_res = ref_ds.crs, ref_ds.res
    from cam2world.zone import Zone
    roi, zmask = Zone.load(proj.zone).layer_mask(layer)
    for name, (dx, dy) in shifts.items():
        stem = name[:-4]
        m = json.load(open(os.path.join(proj.per_image_dir, stem + ".json")))
        assert m["f"] == ref_model["f"] and m["k1"] == ref_model["k1"]           # internes figés
        moved = abs(m["yaw"] - ref_model["yaw"]) + abs(m["pitch"] - ref_model["pitch"])
        assert (moved < 0.05) if (dx, dy) == (0, 0) else (0.2 < moved < 2.0)       # la pose suit l'image
        with rasterio.open(os.path.join(proj.ortho_dir, stem + ".tif")) as ds:
            assert ds.crs == ref_crs and np.allclose(ds.res, ref_res) and ds.count == 4
            assert (ds.width, ds.height) == (roi[2] - roi[0], roi[3] - roi[1])     # emprise de la zone
            alpha = ds.read(4) > 0
            assert not alpha[~zmask].any()                                          # rien hors du polygone
            assert alpha[zmask].mean() > 0.9                                        # la zone est dans le champ
    cli.main(["status", "--project", root])
    assert "Tout est fait" in capsys.readouterr().out

    # relancer ne refait rien ; un nouveau pointage rend tout caduc
    cli.main(["apply", "--project", root])
    assert "3 déjà faite(s)" in capsys.readouterr().out
    later = os.path.getmtime(proj.model) + 100
    os.utime(proj.pairs, (later, later))
    cli.main(["apply", "--project", root])
    report = capsys.readouterr().out
    assert "la référence a changé" in report and "3 image(s) projetée(s)" in report

    # les commandes de détail prennent leurs fichiers dans le projet
    cli.main(["map", "--project", root, "--uv", "600,700"])
    assert "lat=" in capsys.readouterr().out
    cli.main(["ortho", "--project", root, "--cam", str(tmp_path / "photos" / "vue_002.jpg"),
              "--out", str(tmp_path / "une.tif")])
    assert (tmp_path / "une.tif").exists() and "de la zone couverte" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="--project"):
        cli.main(["pick", "--cam", "x.jpg"])                       # ni projet ni fichiers : message clair


def test_init_downloads_the_layer_for_the_zone(wms, layer, layer_path, tmp_path, capsys):
    from cam2world.project import Project
    url, requests = wms
    _photo_folder(tmp_path / "photos")
    zone = _write_zone(tmp_path / "zone.geojson", layer)
    root = str(tmp_path / "projet")
    cli.main(["init", "--images", str(tmp_path / "photos"), "--zone", zone, "--project", root,
              "--url", url, "--res", "0.5", "--margin", "20", "--ref", "vue_002.jpg"])
    proj = Project.load(root)
    assert os.path.basename(proj.ref_image) == "vue_002.jpg"
    got = GeoLayer(proj.layer)
    roi, mask = __import__("cam2world.zone", fromlist=["Zone"]).Zone.load(proj.zone).layer_mask(got)
    assert mask.any() and roi[0] >= 30 and roi[1] >= 30                      # zone entière + marge de 20 m
    assert roi[2] <= got.w - 30 and roi[3] <= got.h - 30
    # `fetch --zone` prend la même emprise
    cli.main(["fetch", "--zone", zone, "--out", str(tmp_path / "z.tif"), "--res", "0.5", "--margin", "20", "--url", url])
    with rasterio.open(tmp_path / "z.tif") as a, rasterio.open(proj.layer) as b:
        assert a.bounds == b.bounds
    # zone hors couverture du service : on le dit, et on indique --layer
    with pytest.raises(SystemExit) as e:
        cli.main(["init", "--images", str(tmp_path / "photos"), "--zone", zone, "--project", str(tmp_path / "p2"),
                  "--url", url, "--wms-layer", Y2005])
    assert "ne montre rien sur cette zone" in str(e.value) and "--layer" in str(e.value)
    assert not (tmp_path / "p2" / "couche.tif").exists()
