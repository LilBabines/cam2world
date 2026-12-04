"""Ancien nom du module : la couche de référence n'est plus forcément une image satellite.
Voir layer.py. `SatImage` reste disponible pour les scripts existants."""
from .layer import GeoLayer

SatImage = GeoLayer

__all__ = ["GeoLayer", "SatImage"]
