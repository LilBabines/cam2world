"""cam2world : projeter une caméra fixe dans le monde réel, sur une couche géoréférencée."""
from .model import CameraModel
from .layer import GeoLayer
from . import calib, gui

SatImage = GeoLayer   # ancien nom, conservé pour les scripts existants

__all__ = ["CameraModel", "GeoLayer", "SatImage", "calib", "gui"]
__version__ = "0.2.0"
