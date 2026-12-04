"""Projet : un dossier d'images d'une caméra fixe + le polygone de la zone photographiée.

Le dossier de projet rassemble tout ce que les commandes produisent, pour qu'on n'ait plus à
répéter les chemins :

    projet/
      cam2world_project.json   où sont les images, la zone, la couche, l'image de référence
      zone.geojson             copie de la zone, en WGS84
      couche.tif               couche de référence (téléchargée, ou celle fournie par --layer)
      reference_pairs.json     paires pointées sur l'image de référence       (cam2world pick)
      modele.json              modèle de la caméra                            (cam2world calib)
      calibration.png          figure de contrôle de la calibration
      images/<nom>_pairs.json, <nom>.json   paires transportées et modèle de chaque image
      ortho/<nom>.tif          chaque image projetée vue de dessus, découpée sur la zone  (cam2world apply)
"""
from __future__ import annotations

import json
import os

FILE = "cam2world_project.json"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")


class ProjectError(ValueError):
    pass


def list_images(folder):
    """Images d'un dossier, triées par nom (sans les sous-dossiers)."""
    if not os.path.isdir(folder):
        raise ProjectError(f"{folder} : dossier d'images introuvable")
    names = sorted(n for n in os.listdir(folder)
                   if n.lower().endswith(IMAGE_EXT) and os.path.isfile(os.path.join(folder, n)))
    return [os.path.join(folder, n) for n in names]


def image_size(path):
    """(largeur, hauteur) sans décoder l'image entière ; None si le fichier n'est pas une image."""
    from PIL import Image
    try:
        with Image.open(path) as im:
            return im.size
    except Exception:
        return None


class Project:
    def __init__(self, root, data):
        self.root = os.path.abspath(root)
        self.data = data

    # ---------- fichier de projet ----------
    @classmethod
    def load(cls, root):
        path = os.path.join(root, FILE)
        if not os.path.exists(path):
            raise ProjectError(f"{root} n'est pas un projet cam2world (pas de {FILE}). "
                               f"Créez-le avec : cam2world init --images DOSSIER --zone ZONE.geojson --project {root}")
        with open(path, encoding="utf-8") as fh:
            return cls(root, json.load(fh))

    def save(self):
        os.makedirs(self.root, exist_ok=True)
        with open(os.path.join(self.root, FILE), "w", encoding="utf-8") as fh:
            json.dump(self.data, fh, indent=2, ensure_ascii=False)

    def _rel(self, path):
        """Chemin enregistré : relatif au projet s'il est dedans, absolu sinon."""
        path = os.path.abspath(path)
        rel = os.path.relpath(path, self.root)
        return path if rel.startswith("..") else rel

    def _abs(self, value):
        return None if not value else (value if os.path.isabs(value) else os.path.join(self.root, value))

    # ---------- chemins ----------
    @property
    def images_dir(self):
        return self._abs(self.data["images_dir"])

    @property
    def ref_image(self):
        return self._abs(self.data["ref_image"])

    @property
    def zone(self):
        return self._abs(self.data.get("zone"))

    @property
    def layer(self):
        return self._abs(self.data["layer"])

    @property
    def plane_z(self):
        return float(self.data.get("plane_z", 0.0))

    @property
    def pairs(self):
        return os.path.join(self.root, "reference_pairs.json")

    @property
    def model(self):
        return os.path.join(self.root, "modele.json")

    @property
    def figure(self):
        return os.path.join(self.root, "calibration.png")

    @property
    def per_image_dir(self):
        return os.path.join(self.root, "images")

    @property
    def ortho_dir(self):
        return os.path.join(self.root, "ortho")

    def images(self):
        """(images de la même taille que la référence, images écartées)."""
        ref = image_size(self.ref_image)
        same, other = [], []
        for p in list_images(self.images_dir):
            (same if image_size(p) == ref else other).append(p)
        return same, other

    def image_model(self, image):
        """Modèle propre à une image (écrit par `apply`), ou None."""
        stem = os.path.splitext(os.path.basename(image))[0]
        for name in (stem + ".json", stem + "_track.json"):
            path = os.path.join(self.per_image_dir, name)
            if os.path.exists(path):
                return path
        return None

    def ortho_path(self, image, ext=".tif"):
        return os.path.join(self.ortho_dir, os.path.splitext(os.path.basename(image))[0] + ext)

    # ---------- état ----------
    def status(self):
        """Où en est le projet : liste de (étape, faite ?, détail) et la prochaine commande."""
        same, other = self.images()
        n_pairs = 0
        if os.path.exists(self.pairs):
            with open(self.pairs, encoding="utf-8") as fh:
                n_pairs = len(json.load(fh).get("pairs", []))
        has_model = os.path.exists(self.model)
        n_models = sum(1 for p in same if self.image_model(p))
        n_ortho = sum(1 for p in same if os.path.exists(self.ortho_path(p)) or os.path.exists(self.ortho_path(p, ".png")))
        steps = [
            ("images", bool(same), f"{len(same)} image(s) dans {self.images_dir}"
             + (f", {len(other)} écartée(s) (autre taille)" if other else "")),
            ("zone", bool(self.zone and os.path.exists(self.zone)), self.zone or "aucune"),
            ("couche de référence", os.path.exists(self.layer), self.layer),
            ("pointage", n_pairs >= 4, f"{n_pairs} paire(s) sur {os.path.basename(self.ref_image)}"),
            ("calibration", has_model, self.model if has_model else "pas encore de modèle"),
            ("projection", bool(same) and n_ortho == len(same), f"{n_ortho}/{len(same)} image(s) projetée(s), "
             f"{n_models} modèle(s) par image"),
        ]
        p = self.root
        if n_pairs < 4:
            nxt = f"cam2world pick --project {p}"
        elif not has_model:
            nxt = f"cam2world calib --project {p}"
        elif n_ortho < len(same):
            nxt = f"cam2world apply --project {p}"
        else:
            nxt = None
        return steps, nxt


def create(root, images_dir, zone_path=None, layer=None, ref=None, plane_z=0.0, log=print,
           res=0.2, margin=100.0, url=None, wms_layer=None, native=False):
    """Prépare un projet : vérifie les images, copie la zone, récupère la couche de référence."""
    from .zone import Zone

    images = list_images(images_dir)
    sizes = {p: image_size(p) for p in images}
    images = [p for p in images if sizes[p]]
    if not images:
        raise ProjectError(f"{images_dir} : aucune image ({', '.join(IMAGE_EXT)})")
    if ref:
        ref = ref if os.path.exists(ref) else os.path.join(images_dir, ref)
        if not os.path.exists(ref) or not image_size(ref):
            raise ProjectError(f"image de référence introuvable ou illisible : {ref}")
    else:
        count = {}
        for p in images:
            count[sizes[p]] = count.get(sizes[p], 0) + 1
        main = max(count, key=count.get)                     # la taille la plus fréquente
        ref = next(p for p in images if sizes[p] == main)
    ref_size = image_size(ref)
    same = [p for p in images if sizes[p] == ref_size]
    log(f"[init] {len(same)} image(s) de {ref_size[0]}x{ref_size[1]} px ; référence : {os.path.basename(ref)}")
    if len(same) < len(images):
        log(f"[init] {len(images) - len(same)} image(s) d'une autre taille seront ignorées : une caméra par projet")

    os.makedirs(root, exist_ok=True)
    proj = Project(root, {"version": 1})
    zone = None
    if zone_path:
        zone = Zone.load(zone_path)
        zone.save(os.path.join(proj.root, "zone.geojson"))
        w, h = zone.size_m()
        log(f"[init] zone : {len(zone.polygons)} polygone(s), emprise d'environ {w:.0f} x {h:.0f} m")

    if layer:
        if not os.path.exists(layer):
            raise ProjectError(f"couche de référence introuvable : {layer}")
        layer_path = os.path.abspath(layer)
    else:
        if zone is None:
            raise ProjectError("sans --layer, il faut --zone pour savoir quelle emprise télécharger")
        from . import fetch as ft
        layer_path = os.path.join(proj.root, "couche.tif")
        if os.path.exists(layer_path):
            log(f"[init] couche de référence déjà présente : {layer_path}")
        else:
            try:
                ft.fetch(layer_path, zone.bbox, res=res, margin=margin, url=url or ft.IGN_WMS,
                         wms_layer=wms_layer or ft.IGN_LAYER, native=native, require_content=True, log=log)
            except ft.FetchError as e:
                raise ProjectError(f"impossible de télécharger une couche de référence : {e}\n"
                                   f"Hors de France, ou sans réseau : fournissez votre propre image géoréférencée "
                                   f"de la zone avec --layer.")
    proj.data.update(images_dir=proj._rel(images_dir), ref_image=proj._rel(ref),
                     zone="zone.geojson" if zone else None, layer=proj._rel(layer_path), plane_z=float(plane_z))
    proj.save()
    return proj
