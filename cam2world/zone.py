"""Zone d'étude : le polygone de ce que la caméra photographie.

Le polygone sert à trois choses : choisir l'emprise de la couche de référence à télécharger,
découper les images projetées, et mesurer quelle part de la zone chaque image couvre.

Formats lus : GeoJSON directement ; Shapefile et GeoPackage si `fiona` ou `pyogrio` est
installé. Un GeoJSON est en WGS84 (longitude, latitude) sauf s'il déclare un autre CRS, comme
le font les exports de QGIS.
"""
from __future__ import annotations

import json
import os

import numpy as np


class ZoneError(ValueError):
    pass


def _rings(geom, out):
    """Accumule dans `out` les polygones d'une géométrie GeoJSON : [(contour, [trous]), ...]."""
    if geom is None:
        return
    kind = geom.get("type")
    if kind == "Polygon":
        rings = [np.asarray(r, float)[:, :2] for r in geom.get("coordinates", []) if len(r) >= 3]
        if rings:
            out.append((rings[0], rings[1:]))
    elif kind == "MultiPolygon":
        for poly in geom.get("coordinates", []):
            _rings({"type": "Polygon", "coordinates": poly}, out)
    elif kind == "GeometryCollection":
        for g in geom.get("geometries", []):
            _rings(g, out)
    elif kind == "Feature":
        _rings(geom.get("geometry"), out)
    elif kind == "FeatureCollection":
        for f in geom.get("features", []):
            _rings(f, out)


def _read_geojson(path):
    with open(path, encoding="utf-8") as fh:
        try:
            doc = json.load(fh)
        except ValueError as e:
            raise ZoneError(f"{path} : GeoJSON illisible ({e})")
    crs = None
    name = ((doc.get("crs") or {}).get("properties") or {}).get("name") if isinstance(doc, dict) else None
    if name and "CRS84" not in name and not name.endswith(":4326"):
        crs = name
    return doc, crs


def _read_with_ogr(path):
    """Autres formats vectoriels, via fiona ou pyogrio s'ils sont installés."""
    try:
        import fiona
    except ImportError:
        fiona = None
    if fiona is not None:
        with fiona.open(path) as src:
            crs = src.crs_wkt or None
            feats = [{"type": "Feature", "geometry": dict(f["geometry"].__geo_interface__)
                      if hasattr(f["geometry"], "__geo_interface__") else f["geometry"]} for f in src]
        return {"type": "FeatureCollection", "features": feats}, crs
    try:
        import pyogrio
    except ImportError:
        raise ZoneError(f"{path} : seul le GeoJSON est lu sans dépendance supplémentaire. Exportez le polygone "
                        f"en GeoJSON (QGIS : clic droit sur la couche > Exporter), ou installez fiona.")
    gdf = pyogrio.read_dataframe(path)
    return json.loads(gdf.to_json()), (gdf.crs.to_wkt() if gdf.crs is not None else None)


class Zone:
    """Un ou plusieurs polygones, en longitude/latitude WGS84."""

    def __init__(self, polygons, source=None):
        if not polygons:
            raise ZoneError("La zone ne contient aucun polygone.")
        self.polygons = polygons          # [(contour (N,2) lon/lat, [trous])]
        self.source = source

    @classmethod
    def load(cls, path):
        if not os.path.exists(path):
            raise ZoneError(f"{path} : fichier de zone introuvable")
        if os.path.splitext(path)[1].lower() in (".geojson", ".json"):
            doc, crs = _read_geojson(path)
        else:
            doc, crs = _read_with_ogr(path)
        polys = []
        _rings(doc, polys)
        if not polys:
            raise ZoneError(f"{path} : aucun polygone (il faut une surface, pas des points ni des lignes)")
        if crs:
            from pyproj import Transformer
            tr = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)

            def conv(r):
                x, y = tr.transform(r[:, 0], r[:, 1])
                return np.column_stack([x, y])
            polys = [(conv(ext), [conv(h) for h in holes]) for ext, holes in polys]
        allpts = np.vstack([ext for ext, _ in polys])
        if not np.isfinite(allpts).all() or np.abs(allpts[:, 0]).max() > 180 or np.abs(allpts[:, 1]).max() > 90:
            raise ZoneError(f"{path} : coordonnées hors des bornes longitude/latitude. Le fichier est sans doute "
                            f"dans une projection non déclarée : exportez-le en WGS84 (EPSG:4326).")
        return cls(polys, source=path)

    @property
    def bbox(self):
        """(lon_min, lat_min, lon_max, lat_max)."""
        pts = np.vstack([ext for ext, _ in self.polygons])
        return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())

    @property
    def center(self):
        lon0, lat0, lon1, lat1 = self.bbox
        return (lat0 + lat1) / 2, (lon0 + lon1) / 2

    def size_m(self):
        """(largeur, hauteur) approximatives de l'emprise, en mètres."""
        lon0, lat0, lon1, lat1 = self.bbox
        k = 111320.0
        return (lon1 - lon0) * k * np.cos(np.radians((lat0 + lat1) / 2)), (lat1 - lat0) * k

    def save(self, path):
        """Écrit la zone en GeoJSON WGS84."""
        def ring(r):
            r = [[float(x), float(y)] for x, y in r]
            return r if r[0] == r[-1] else r + [r[0]]
        geom = {"type": "MultiPolygon",
                "coordinates": [[ring(ext)] + [ring(h) for h in holes] for ext, holes in self.polygons]}
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"type": "FeatureCollection",
                       "features": [{"type": "Feature", "properties": {"name": "zone"}, "geometry": geom}]}, fh)

    def layer_mask(self, layer):
        """Découpe de la zone sur la grille d'une couche de référence.
        Retourne (roi, masque) : roi = (col0, row0, col1, row1) de l'emprise de la zone dans la
        couche, masque booléen de cette fenêtre (vrai à l'intérieur du polygone)."""
        import cv2
        if not layer.has_crs:
            raise ZoneError("La couche de référence n'a pas de CRS : impossible d'y placer le polygone de zone.")
        px = [(layer.lonlat_to_pixel(ext), [layer.lonlat_to_pixel(h) for h in holes])
              for ext, holes in self.polygons]
        allpx = np.vstack([e for e, _ in px])
        c0, r0 = np.floor(allpx.min(axis=0) + 1e-6).astype(int)     # 1e-6 : bruit numérique des projections
        c1, r1 = np.ceil(allpx.max(axis=0) - 1e-6).astype(int)
        c0, r0, c1, r1 = max(c0, 0), max(r0, 0), min(c1, layer.w), min(r1, layer.h)
        if c1 <= c0 or r1 <= r0:
            raise ZoneError("La zone est entièrement hors de la couche de référence.")
        mask = np.zeros((r1 - r0, c1 - c0), np.uint8)
        for ext, holes in px:
            one = np.zeros_like(mask)
            cv2.fillPoly(one, [np.round(ext - [c0, r0]).astype(np.int32)], 255)
            for h in holes:
                cv2.fillPoly(one, [np.round(h - [c0, r0]).astype(np.int32)], 0)
            mask |= one
        return (int(c0), int(r0), int(c1), int(r1)), mask > 0
