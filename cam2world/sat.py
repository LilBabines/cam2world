"""Image satellite : conversion pixels <-> repère sol métrique.

Deux cas :
  * GeoTIFF géoréférencé (rasterio installé) : repère sol = CRS projeté de l'image s'il est
    métrique (UTM...). Si l'image est en coordonnées géographiques (EPSG:4326, degrés), le
    repère sol devient la zone UTM locale : tout reste en mètres, nord vers +Y.
  * Image simple (PNG/JPG) + résolution au sol `gsd` (m/pixel) : repère sol local
    X = col * gsd, Y = -row * gsd (nord en haut de l'image).
"""
from __future__ import annotations

import numpy as np
import cv2

try:
    import rasterio
    from rasterio.transform import xy as _rio_xy, rowcol as _rio_rowcol
    _HAS_RIO = True
except ImportError:  # pragma: no cover
    _HAS_RIO = False


class SatImage:
    def __init__(self, path, gsd=None):
        self.path = path
        self.transform = None
        self.crs = None
        if _HAS_RIO and path.lower().endswith((".tif", ".tiff")):
            with rasterio.open(path) as ds:
                self.transform = ds.transform if ds.transform and not ds.transform.is_identity else None
                self.crs = ds.crs
                arr = ds.read()
            img = np.moveaxis(arr, 0, -1)
            if img.shape[2] >= 3:
                img = img[:, :, :3][:, :, ::-1]  # RGB -> BGR (convention OpenCV)
            else:
                img = np.repeat(img[:, :, :1], 3, axis=2)
            if img.dtype != np.uint8:
                lo, hi = np.percentile(img, [1, 99])
                img = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
            self.img = np.ascontiguousarray(img)
            if self.transform is None and gsd is None:
                raise ValueError("GeoTIFF sans géoréférencement : fournir gsd.")
            self._setup_metric_frame()
        else:
            self.img = cv2.imread(path, cv2.IMREAD_COLOR)
            if self.img is None:
                raise FileNotFoundError(path)
            if gsd is None:
                raise ValueError("Image non géoréférencée : fournir gsd (m/pixel).")
        self.gsd_fallback = gsd
        self.h, self.w = self.img.shape[:2]
        g = self.gsd()
        if not (0.01 < g < 100):
            raise ValueError(f"GSD calculé = {g:g} m/px : le repère sol n'est pas métrique. "
                             f"Vérifiez le CRS du GeoTIFF (CRS lu : {self.crs}).")

    def _setup_metric_frame(self):
        """Si le CRS de l'image est en degrés, on travaille dans la zone UTM locale."""
        self.metric_crs = self.crs
        self._to_metric = self._from_metric = None
        if self.transform is None or self.crs is None or not self.crs.is_geographic:
            return
        from pyproj import CRS, Transformer
        from pyproj.aoi import AreaOfInterest
        from pyproj.database import query_utm_crs_info
        # centre de l'image en lon/lat
        lon, lat = _rio_xy(self.transform, self.img.shape[0] / 2, self.img.shape[1] / 2)
        infos = query_utm_crs_info(datum_name="WGS 84",
                                   area_of_interest=AreaOfInterest(lon, lat, lon, lat))
        self.metric_crs = CRS.from_epsg(infos[0].code)
        self._to_metric = Transformer.from_crs(self.crs, self.metric_crs, always_xy=True)
        self._from_metric = Transformer.from_crs(self.metric_crs, self.crs, always_xy=True)
        print(f"[sat] CRS de l'image en degrés ({self.crs}) -> repère sol {self.metric_crs.name}")

    @property
    def georeferenced(self):
        return self.transform is not None

    def gsd(self):
        if self.transform is not None:
            c = np.array([[self.w / 2, self.h / 2], [self.w / 2 + 1, self.h / 2]])
            g = self.pixel_to_ground(c)
            return float(np.linalg.norm(g[1] - g[0]))
        return float(self.gsd_fallback)

    def pixel_to_ground(self, colrow):
        cr = np.asarray(colrow, float).reshape(-1, 2)
        if self.transform is not None:
            xs, ys = _rio_xy(self.transform, cr[:, 1], cr[:, 0], offset="center")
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
            cols, rows = (~self.transform) * (np.asarray(xs), np.asarray(ys))
            return np.column_stack([cols, rows])
        g = self.gsd_fallback
        return np.column_stack([XY[:, 0] / g, -XY[:, 1] / g])

    def latlon_to_ground(self, lat, lon):
        if self.crs is None:
            raise ValueError("Pas de CRS : impossible de convertir lat/lon (image non géoréférencée).")
        from pyproj import Transformer
        tr = Transformer.from_crs("EPSG:4326", self.metric_crs, always_xy=True)
        x, y = tr.transform(lon, lat)
        return float(x), float(y)

    def ground_to_latlon(self, X, Y):
        if self.crs is None:
            raise ValueError("Pas de CRS.")
        from pyproj import Transformer
        tr = Transformer.from_crs(self.metric_crs, "EPSG:4326", always_xy=True)
        lon, lat = tr.transform(X, Y)
        return float(lat), float(lon)
