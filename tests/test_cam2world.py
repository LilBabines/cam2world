"""Tests sur données synthétiques : aucune image réelle n'est nécessaire.

Une couche géoréférencée de 600 x 500 px est fabriquée dans un dossier temporaire, une caméra
de paramètres connus y est posée, et on vérifie que chaque étape retrouve la vérité.
"""
import json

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
