"""cam2world : projeter les images d'une caméra fixe dans le monde réel, vu de dessus."""
from .model import CameraModel
from .layer import GeoLayer
from .zone import Zone
from .project import Project
from . import calib, gui

SatImage = GeoLayer   # ancien nom, conservé pour les scripts existants

__all__ = ["CameraModel", "GeoLayer", "SatImage", "Zone", "Project", "calib", "gui"]
__version__ = "0.3.0"
