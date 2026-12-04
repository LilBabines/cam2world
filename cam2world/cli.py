"""cam2world : projeter les images d'une caméra fixe dans le monde réel, vu de dessus.

Cas courant — un dossier d'images et le polygone de la zone photographiée :

  cam2world init   --images photos/ --zone zone.geojson --project projet/
  cam2world pick   --project projet/      pointer des points communs image / couche de référence
  cam2world calib  --project projet/      estimer la caméra, contrôler la figure
  cam2world apply  --project projet/      projeter toutes les images, découpées sur la zone
  cam2world status --project projet/      où en est le projet

Commandes de détail (chacune accepte --project, ou ses fichiers un par un) :

  cam2world fetch  --zone zone.geojson --out couche.tif      télécharger une couche de référence
  cam2world viz    --cam a.jpg --layer couche.tif --pairs a_pairs.json --model a.json
  cam2world ortho  --cam a.jpg --layer couche.tif --model a.json --out a_ortho.tif [--zone zone.geojson]
  cam2world map    --layer couche.tif --model a.json --uv 1234,2345      (pixels -> sol / lat-lon)
  cam2world track, joint, relayer : voir le README

Sans installation : python -m cam2world ... depuis la racine du dépôt.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

import cv2
import numpy as np

from .model import CameraModel
from .layer import GeoLayer
from . import calib, gui, track as trk, timewin as tw


def save_model(model, path, layer, extra=None):
    """Sauve le modèle en ajoutant les coordonnées géographiques de la caméra (lisibles,
    et directement utilisables dans QGIS)."""
    d = model.to_dict()
    d.update(extra or {})
    if layer.has_crs:
        lat, lon = layer.ground_to_latlon(model.Xc, model.Yc)
        d["lat"] = round(lat, 8)
        d["lon"] = round(lon, 8)
        d["crs_xy"] = str(layer.metric_crs)          # CRS de Xc, Yc (mètres)
        d["crs_xy_epsg"] = layer.metric_crs.to_epsg()
    d["_note"] = ("Xc, Yc en mètres dans crs_xy ; lat/lon en degrés WGS84 (EPSG:4326). "
                  "yaw = cap de l'axe optique en degrés, horaire depuis le nord ; "
                  "pitch < 0 = vers le bas ; Zc = hauteur au-dessus du plan de référence.")
    with open(path, "w") as fh:
        json.dump(d, fh, indent=2, ensure_ascii=False)
    return d


def save_geojson(path, models, layer, names=None, z_plane=0.0, fov_m=None):
    """GeoJSON WGS84 pour QGIS : un point par caméra (avec ses paramètres en attributs)
    et l'emprise au sol de chaque image en polygone."""
    if not layer.has_crs:
        print("[geojson] couche de référence sans CRS : pas de sortie GeoJSON")
        return
    names = names or [f"site {i}" for i in range(len(models))]
    feats = []
    for m, name in zip(models, names):
        lat, lon = layer.ground_to_latlon(m.Xc, m.Yc)
        props = dict(name=name, role="camera", f_px=round(m.f, 1), height_m=round(m.Zc, 2),
                     yaw_deg=round(m.yaw, 2), pitch_deg=round(m.pitch, 2), roll_deg=round(m.roll, 2),
                     k1=round(m.k1, 5), k2=round(m.k2, 5), k3=round(m.k3, 5),
                     fov_deg=round(2 * np.degrees(np.arctan(m.w / (2 * m.f))), 1))
        feats.append(dict(type="Feature", properties=props,
                          geometry=dict(type="Point", coordinates=[lon, lat])))
        # emprise : bord de l'image rétro-projeté au sol
        md = fov_m if fov_m else 40 * m.Zc
        w, h = m.w - 1, m.h - 1
        n = 60
        border = np.vstack([np.column_stack([np.linspace(0, w, n), np.zeros(n)]),
                            np.column_stack([np.full(n, w), np.linspace(0, h, n)]),
                            np.column_stack([np.linspace(w, 0, n), np.full(n, h)]),
                            np.column_stack([np.zeros(n), np.linspace(h, 0, n)])])
        P, ok = m.image_to_ground(border, z_plane)
        d = np.linalg.norm(P[:, :2] - m.C()[:2], axis=1)
        ok &= d < md
        if ok.sum() > 3:
            ring = [list(layer.ground_to_latlon(x, y))[::-1] for x, y in P[ok, :2]]
            ring.append(ring[0])
            feats.append(dict(type="Feature",
                              properties=dict(name=name, role="emprise", max_dist_m=round(md)),
                              geometry=dict(type="Polygon", coordinates=[ring])))
    with open(path, "w") as fh:
        json.dump(dict(type="FeatureCollection",
                       crs=dict(type="name", properties=dict(name="urn:ogc:def:crs:OGC:1.3:CRS84")),
                       features=feats), fh, indent=1)
    print(f"[geojson] {len(models)} caméras + emprises : {path}  (WGS84, à ouvrir dans QGIS)")


def _load_cam(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        sys.exit(f"Image caméra introuvable : {path}")
    return img


def _model_crs(model_path):
    """Repère sol (EPSG ou WKT) dans lequel un modèle a été calibré, None si inconnu."""
    if not model_path:
        return None
    try:
        with open(model_path) as fh:
            d = json.load(fh)
    except (OSError, ValueError):
        return None
    return d.get("crs_xy_epsg") or d.get("crs_xy")


def _load_layer(args, model_path=None, path=None):
    """Ouvre la couche de référence. Avec un modèle, la couche est ramenée dans le repère sol
    du modèle : un modèle calibré sur une couche sert tel quel sur une autre."""
    try:
        return GeoLayer(path or args.layer, gsd=args.gsd, metric_crs=_model_crs(model_path))
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"Couche de référence : {e}")


def legacy_to_model(legacy_path, layer, w, h, cam_px=None):
    """Convertit ton fichier {intrinsics, extrinsics, georeference} en CameraModel.
    La position vient de lat/lon (couche géoréférencée requise) ou de --cam-px col,row sur la couche de référence."""
    with open(legacy_path) as fh:
        d = json.load(fh)["parameters"]
    intr, ext, geo = d["intrinsics"], d["extrinsics"], d["georeference"]
    dc = intr.get("dist_coeffs", {})
    if cam_px is not None:
        X, Y = layer.pixel_to_ground(cam_px)[0]
    elif layer.has_crs and "lat" in geo:
        X, Y = layer.latlon_to_ground(geo["lat"], geo["lon"])
    else:
        sys.exit("Position caméra : couche de référence sans CRS, donnez --cam-px col,row")
    f = 0.5 * (intr.get("fx", w) + intr.get("fy", w))
    m = CameraModel(w=w, h=h, f=f, Xc=X, Yc=Y, Zc=ext["camera_height"],
                    yaw=ext.get("yaw_deg", 0.0) + geo.get("north_offset_deg", 0.0),
                    pitch=ext["pitch_deg"], roll=ext.get("roll_deg", 0.0),
                    k1=dc.get("k1", 0), k2=dc.get("k2", 0), k3=dc.get("k3", 0),
                    p1=dc.get("p1", 0), p2=dc.get("p2", 0))
    return m


def _pair(txt, what):
    """'a,b' -> (float, float), ou message d'erreur clair."""
    try:
        a, b = (float(v) for v in txt.split(","))
    except ValueError:
        sys.exit(f"{what} : deux nombres séparés par une virgule attendus, reçu {txt!r}")
    return a, b


def _looks_like_latlon(layer, a, b):
    """Vrai si (a, b) lu comme (lat, lon) tombe dans l'emprise de la couche de référence."""
    if not layer.has_crs or not (-90 <= a <= 90 and -180 <= b <= 180):
        return False
    try:
        c, r = layer.ground_to_pixel([layer.latlon_to_ground(a, b)])[0]
    except Exception:
        return False
    return bool(np.isfinite([c, r]).all() and 0 <= c <= layer.w and 0 <= r <= layer.h)


def _resolve(args, need=()):
    """Complète les options absentes à partir du projet (--project) puis vérifie qu'il ne manque
    rien. Retourne le projet, ou None quand la commande est utilisée sans projet."""
    proj = None
    if getattr(args, "project", None):
        from .project import Project, ProjectError
        try:
            proj = Project.load(args.project)
        except ProjectError as e:
            sys.exit(str(e))
        for name, value in (("cam", proj.ref_image), ("layer", proj.layer), ("pairs", proj.pairs),
                            ("gsd", proj.data.get("gsd")), ("plane_z", proj.plane_z)):
            if hasattr(args, name) and getattr(args, name) is None:
                setattr(args, name, value)
    if hasattr(args, "plane_z") and args.plane_z is None:
        args.plane_z = 0.0
    missing = [n for n in need if getattr(args, n, None) is None]
    if missing:
        sys.exit("Option(s) manquante(s) : " + ", ".join("--" + n.replace("_", "-") for n in missing)
                 + " (ou --project DOSSIER)")
    return proj


def _project_model(proj, args):
    """Avec un projet, le modèle par défaut est celui de l'image demandée s'il existe (écrit par
    `apply`), sinon le modèle de référence."""
    if proj is None or args.model is not None:
        return
    own = proj.image_model(args.cam) if getattr(args, "cam", None) else None
    if own or os.path.exists(proj.model):
        args.model = own or proj.model


def cmd_pick(args):
    proj = _resolve(args, ("cam", "layer", "pairs"))
    _project_model(proj, args)
    cam = _load_cam(args.cam)
    layer = _load_layer(args, args.model)
    pairs, horizon, meta_pick = None, None, None
    if args.pairs and os.path.exists(args.pairs):
        uv, sp, meta_pick = gui.load_pairs(args.pairs)
        pairs, horizon = (uv, sp), meta_pick["horizon"]
        print(f"[pick] {len(uv)} paires et {len(horizon)} points d'horizon existants chargés")
    model = CameraModel.load(args.model) if args.model else None
    kw = dict(pairs=pairs, model=model, z_plane=args.plane_z, horizon=horizon, meta=meta_pick)
    if args.ui == "tk":
        from .gui_tk import TkPairPicker
        TkPairPicker(cam, layer, args.pairs, **kw)
    else:
        gui.PairPicker(cam, layer, args.pairs, **kw)
    if proj:
        print(f"[pick] ensuite : cam2world calib --project {args.project}")


def cmd_calib(args):
    proj = _resolve(args, ("cam", "layer", "pairs"))
    if proj:
        args.out = args.out or proj.model
        args.fig = proj.figure if args.fig is None else args.fig
    if not args.out:
        sys.exit("Option manquante : --out (modèle JSON de sortie), ou --project DOSSIER")
    if not os.path.exists(args.pairs):
        sys.exit(f"{args.pairs} : pas encore de paires. Pointez-les d'abord avec `cam2world pick`.")
    cam = _load_cam(args.cam)
    h, w = cam.shape[:2]
    layer = _load_layer(args, None if args.init else args.model_init)
    uv, layer_px, meta = gui.load_pairs(args.pairs)
    horizon = meta["horizon"] if args.horizon_weight > 0 else np.zeros((0, 2))
    ground = layer.pixel_to_ground(layer_px)
    free = args.free.split(",")
    print(f"[calib] {len(uv)} paires, {len(horizon)} points d'horizon (poids {args.horizon_weight}), "
          f"paramètres libres : {free}, résolution de la couche = {layer.gsd():.2f} m/px")

    init = None
    if args.init:
        cam_px = tuple(map(float, args.cam_px.split(","))) if args.cam_px else None
        init = legacy_to_model(args.init, layer, w, h, cam_px)
        print("[calib] init depuis fichier :", init)
    elif args.model_init:
        init = CameraModel.load(args.model_init)

    # --- a priori : c'est ici que sert ton "±10 m" ---
    priors = {}
    given = [o for o, v in (("--prior-pos", args.prior_pos), ("--prior-latlon", args.prior_latlon),
                            ("--prior-xy", args.prior_xy)) if v]
    if len(given) > 1:
        sys.exit(f"Un seul a priori de position à la fois ({', '.join(given)} donnés).")
    XY = None
    if args.prior_latlon:
        lat, lon = _pair(args.prior_latlon, "--prior-latlon LAT,LON")
        if not layer.has_crs:
            sys.exit("--prior-latlon : la couche de référence n'a pas de CRS, utilisez --prior-pos COL,ROW")
        XY = layer.latlon_to_ground(lat, lon)
    elif args.prior_xy:
        XY = _pair(args.prior_xy, "--prior-xy X,Y")
    elif args.prior_pos:
        col, row = _pair(args.prior_pos, "--prior-pos COL,ROW")
        if _looks_like_latlon(layer, col, row):
            sys.exit(f"--prior-pos {args.prior_pos} ressemble à lat,lon (ce point tombe dans la couche "
                     f"de référence) alors que --prior-pos attend des pixels col,row. "
                     f"Utilisez --prior-latlon {args.prior_pos}")
        XY = layer.pixel_to_ground([[col, row]])[0]
    if XY is not None:
        priors["Xc"] = (float(XY[0]), args.prior_sigma); priors["Yc"] = (float(XY[1]), args.prior_sigma)
    elif init is not None:
        priors["Xc"] = (init.Xc, args.prior_sigma); priors["Yc"] = (init.Yc, args.prior_sigma)
    if args.prior_h:
        hv, hs = (args.prior_h.split(",") + [str(args.prior_sigma)])[:2]
        priors["Zc"] = (float(hv), float(hs))
    elif init is not None:
        priors["Zc"] = (init.Zc, args.prior_sigma)
    if args.prior_f:
        fv, fs = (args.prior_f.split(",") + [str(0.1 * w)])[:2]
        priors["f"] = (float(fv), float(fs))
    if priors:
        print("[calib] a priori :", {k: f"{v[0]:.1f} ± {v[1]:.1f}" for k, v in priors.items()})
    bounds = {}
    for b in args.bound or []:
        n, lo, hi = b.split(",")
        bounds[n] = (float(lo), float(hi))
    if bounds:
        print("[calib] bornes :", bounds)
    fixed = {}
    for item in (args.set.split(",") if args.set else []):
        n, v = item.split("=")
        fixed[n.strip()] = float(v)
    if fixed:
        print("[calib] paramètres imposés :", fixed)
    kw = dict(priors=priors, prior_px=args.prior_px, bounds=bounds,
              horizon=horizon, horizon_w=args.horizon_weight, fixed=fixed)

    model, inl, res = calib.fit(ground, uv, w, h, free=free, init=init, f0=args.f0,
                                z_plane=args.plane_z, ransac_px=args.ransac_px,
                                f_scale=args.f_scale, verbose=1 if args.verbose else 0, **kw)
    loo = None
    if args.loo:
        print("[calib] validation leave-one-out…")
        loo = calib.leave_one_out(model, ground[inl], uv[inl], free, args.plane_z, args.f_scale, **kw)
        full = (np.full(len(uv), np.nan), np.full(len(uv), np.nan))
        full[0][inl], full[1][inl] = loo
        loo = full
    print()
    print(calib.report(model, ground, uv, inl, args.plane_z, loo, horizon=horizon))
    if layer.has_crs:
        lat, lon = layer.ground_to_latlon(model.Xc, model.Yc)
        print(f"\nPosition caméra estimée : lat={lat:.6f} lon={lon:.6f} h={model.Zc:.1f} m")
    fov = 2 * np.degrees(np.arctan(w / (2 * model.f)))
    print(f"Champ horizontal ≈ {fov:.1f}°  ; pixel au sol sur l'axe optique ≈ "
          f"{model.Zc / max(np.tan(np.radians(-model.pitch)), 1e-6) / model.f:.3f} m (transversal)")

    if args.compare_dist:
        print("\n[calib] comparaison des modèles de distorsion (leave-one-out, inliers) :")
        cmp = calib.compare_distortion_models(ground[inl], uv[inl], model, free, args.plane_z, **kw)
        for k, v in cmp.items():
            print(f"  {k:12s}  ajust. RMS {v['rms_px']:7.2f} px | LOO médiane {v['loo_px']:7.2f} px "
                  f"{v['loo_m']:6.2f} m")
        print("  -> garder le modèle le plus simple dont l'erreur LOO n'est pas battue nettement.")

    save_model(model, args.out, layer)
    print(f"\n[calib] modèle sauvé : {args.out}")
    if layer.has_crs:
        save_geojson(os.path.splitext(args.out)[0] + ".geojson", [model], layer,
                     [os.path.basename(args.cam)], args.plane_z)
    if args.fig:
        gui.plot_residuals(cam, layer, model, uv, layer_px, inl, args.plane_z, out=args.fig, show=False,
                           grid_step_m=args.grid, horizon=horizon, grid_align=args.grid_align)
    if proj:
        print(f"[calib] regardez {args.fig or 'la figure (--fig)'} : si les croix tombent sur les cercles, "
              f"projetez toutes les images avec : cam2world apply --project {args.project}")


def cmd_viz(args):
    proj = _resolve(args, ("cam", "layer", "pairs"))
    _project_model(proj, args)
    if not args.model:
        sys.exit("Option manquante : --model (ou un projet déjà calibré)")
    cam = _load_cam(args.cam)
    layer = _load_layer(args, args.model)
    model = CameraModel.load(args.model)
    uv, layer_px, meta = gui.load_pairs(args.pairs)
    ground = layer.pixel_to_ground(layer_px)
    inl = calib.robust_inliers(model, ground, uv, args.plane_z)
    gui.plot_residuals(cam, layer, model, uv, layer_px, inl, args.plane_z, out=args.out,
                       show=not args.no_show, max_dist=args.max_dist, grid_step_m=args.grid,
                       horizon=meta["horizon"], grid_align=args.grid_align)


def _zone_window(zone_path, layer):
    """(roi, masque) d'un fichier de zone sur la grille de la couche."""
    from .zone import Zone, ZoneError
    try:
        return Zone.load(zone_path).layer_mask(layer)
    except ZoneError as e:
        sys.exit(f"Zone : {e}")


def project_image(cam, model, layer, plane_z=0.0, max_dist=None, roi=None, zone_mask=None, alpha=0.6):
    """Projette une image caméra vue de dessus sur la grille de la couche.
    Retourne (photo projetée, masque, superposition, part couverte) ; avec un masque de zone,
    la projection est découpée sur la zone et la part couverte est celle de la zone."""
    ortho, mask, overlay = gui.ortho_warp(cam, model, layer, plane_z, max_dist, roi, alpha)
    if zone_mask is None:
        return ortho, mask, overlay, float(mask.mean())
    mask = mask & zone_mask
    ortho[~mask] = 0
    c0, r0 = max(roi[0], 0), max(roi[1], 0)
    base = layer.img[r0:r0 + mask.shape[0], c0:c0 + mask.shape[1]]
    overlay[~mask] = base[~mask]
    return ortho, mask, overlay, float(mask[zone_mask].mean()) if zone_mask.any() else 0.0


def _write_projection(layer, path, ortho, mask, roi):
    """Photo projetée seule, transparente hors champ : GeoTIFF si possible, sinon image simple."""
    origin = (max(roi[0], 0), max(roi[1], 0)) if roi else (0, 0)
    if os.path.splitext(path)[1].lower() in (".tif", ".tiff") and layer.georeferenced:
        layer.write_geotiff(path, ortho, mask=mask, origin=origin)
        return True
    img = ortho
    if os.path.splitext(path)[1].lower() == ".png":
        img = np.dstack([ortho, np.where(mask, 255, 0).astype(np.uint8)])       # canal alpha
    try:
        done = cv2.imwrite(path, img)
    except cv2.error:
        done = False
    if not done:
        raise OSError(f"écriture impossible : {path} (extension non gérée ou dossier protégé)")
    return False


def cmd_ortho(args):
    proj = _resolve(args, ("cam", "layer"))
    _project_model(proj, args)
    if proj:
        args.zone = args.zone or proj.zone
        args.out = args.out or proj.ortho_path(args.cam, ".tif")
    for name in ("model", "out"):
        if not getattr(args, name):
            sys.exit(f"Option manquante : --{name} (ou --project DOSSIER)")
    cam = _load_cam(args.cam)
    layer = _load_layer(args, args.model)
    model = CameraModel.load(args.model)
    roi, zone_mask = None, None
    if args.roi and args.zone:
        sys.exit("--roi et --zone délimitent tous deux la sortie : n'en donnez qu'un")
    if args.roi:
        try:
            roi = tuple(int(v) for v in args.roi.split(","))
            assert len(roi) == 4
        except (ValueError, AssertionError):
            sys.exit(f"--roi : quatre entiers col0,row0,col1,row1 attendus, reçu {args.roi!r}")
    elif args.zone:
        roi, zone_mask = _zone_window(args.zone, layer)
    root, ext = os.path.splitext(args.out)
    ext = ext or ".png"
    out_main, out_only = root + ext, f"{root}_ortho_only{ext}"
    os.makedirs(os.path.dirname(os.path.abspath(out_main)), exist_ok=True)
    try:
        ortho, mask, overlay, cover = project_image(cam, model, layer, args.plane_z, args.max_dist, roi,
                                                    zone_mask, args.alpha)
    except ValueError as e:
        sys.exit(f"[ortho] {e}")
    if ext.lower() in (".tif", ".tiff") and layer.georeferenced:
        # sortie géoréférencée : se superpose directement à la couche dans un SIG
        origin = (max(roi[0], 0), max(roi[1], 0)) if roi else (0, 0)
        try:
            layer.write_geotiff(out_main, overlay, origin=origin)
            layer.write_geotiff(out_only, ortho, mask=mask, origin=origin)
        except Exception as e:
            sys.exit(f"[ortho] écriture GeoTIFF impossible : {e}")
        kind = "GeoTIFF géoréférencés, dans le CRS de la couche"
    else:
        for path, im in ((out_main, overlay), (out_only, ortho)):
            try:
                done = cv2.imwrite(path, im)
            except cv2.error:
                done = False
            if not done:
                sys.exit(f"[ortho] écriture impossible : {path} (extension non gérée ou dossier protégé)")
        kind = "images simples" + (" ; --out en .tif pour une sortie géoréférencée"
                                   if layer.georeferenced else "")
    print(f"[ortho] {out_main} (superposition) et {out_only} (photo projetée seule) écrits — {kind} ; "
          f"{cover * 100:.1f}% de la zone couverte")


def cmd_track(args):
    """Transporte les paires d'une image de référence vers d'autres images de la même zone."""
    ref = _load_cam(args.ref)
    uv0, layer_px, meta = gui.load_pairs(args.ref_pairs)
    hz0 = meta["horizon"]
    print(f"[track] référence : {args.ref} — {len(uv0)} paires, {len(hz0)} pts horizon")
    outs = []
    for path in args.cam:
        img = _load_cam(path)
        if img.shape[:2] != ref.shape[:2]:
            sys.exit(f"{path} : taille différente de la référence")
        out = args.out_pattern.format(stem=os.path.splitext(os.path.basename(path))[0])
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            out = os.path.join(args.out_dir, os.path.basename(out))

        # un fichier de paires déjà présent (transport précédent, retouches manuelles) est
        # repris tel quel : on ne réécrase pas le travail déjà fait
        if os.path.exists(out) and not args.overwrite:
            uv_e, sp_e, meta_e = gui.load_pairs(out)
            print(f"[track] {os.path.basename(path)} : paires existantes reprises ({out} — "
                  f"{len(uv_e)} paires, {len(meta_e['horizon'])} pts horizon). "
                  f"--overwrite pour repartir de la référence.")
            outs.append((path, out))
            continue

        try:
            M, inl, _ = trk.estimate_image_transform(ref, img, kind=args.mode,
                                                      ransac_px=args.ransac_px)
        except RuntimeError as e:
            print(f"[track] {path} : {e} — points recopiés sans transformation")
            M, inl = np.eye(3), 0
        uv = trk.apply_transform(M, uv0)
        hz = trk.apply_transform(M, hz0) if len(hz0) else hz0
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        if not inside.all():
            print(f"[track] {path} : {(~inside).sum()} point(s) sortis de l'image, conservés quand même")
        gui.save_pairs(out, uv, layer_px, {"layer_image": meta.get("layer_image"), "from_pairs": args.ref_pairs,
                                         "from_image": args.ref, "image": path,
                                         "transform": [list(map(float, r)) for r in M],
                                         "transform_kind": args.mode, "transform_inliers": inl},
                       horizon=hz)
        print(f"[track] {path} -> {out}")
        outs.append((path, out))

    if not args.edit:
        print(f"\n[track] {len(outs)} fichier(s) de paires écrit(s). Ajoutez --edit pour les "
              f"vérifier et les retoucher dans l'interface ('a' = ajustement en bloc, glisser un "
              f"point pour le bouger, 'q' = sauver et passer au suivant).")
    if not args.edit and args.model is None:
        return

    # --layer facultatif : le chemin de la couche est déjà dans le fichier de paires
    layer_path = args.layer or meta.get("layer_image")
    if not layer_path or not os.path.exists(layer_path):
        sys.exit(f"couche de référence introuvable ({layer_path!r}). Précisez --layer chemin/ref.tif")
    layer = _load_layer(args, args.model, path=layer_path)
    ref_model = CameraModel.load(args.model) if args.model else None

    free = args.free.split(",")
    inter = [n for n in free if n in calib.INTR_NAMES]
    if inter and ref_model is not None:
        sys.exit(f"--free contient des paramètres internes ({inter}) : interdit dans track, "
                 f"les internes viennent de --model et restent figés.")

    def make_refit(ref):
        """Recalibrage pose seule (internes figés) utilisé par l'interface et au démarrage."""
        intr = {n: getattr(ref, n) for n in calib.INTR_NAMES}

        def _refit(uv, layer_px, horizon):
            ground = layer.pixel_to_ground(layer_px)
            hz = horizon if args.horizon_weight > 0 else np.zeros((0, 2))
            priors = {n: (getattr(ref, n), args.prior_sigma) for n in ("Xc", "Yc", "Zc") if n in free}
            m, inl, _ = calib.fit(ground, uv, ref.w, ref.h, free=free, init=ref, fixed=intr,
                                  z_plane=args.plane_z, horizon=hz, horizon_w=args.horizon_weight,
                                  priors=priors, verbose=-1)
            e_px, e_m, _ = calib.errors(m, ground, uv, args.plane_z)
            txt = (f"{inl.sum()}/{len(uv)} pts, médiane {np.median(e_px[inl]):.1f} px / "
                   f"{np.median(e_m[inl]):.2f} m")
            return m, txt
        return _refit

    refit = make_refit(ref_model) if ref_model is not None else None

    if args.edit:
        from .gui_tk import TkPairPicker
        for i, (path, out) in enumerate(outs, 1):
            uv, sp, m2 = gui.load_pairs(out)
            # pose de départ estimée sur les points transportés : la croix "prédit" correspond
            # alors à cette image et non à l'image de référence
            model_i, txt = (refit(uv, sp, m2["horizon"]) if refit and len(uv) >= 4 else (ref_model, ""))
            print(f"[track] édition {i}/{len(outs)} : {os.path.basename(path)} -> {out}"
                  + (f"  [pose initiale : {txt}]" if txt else "")
                  + "\n          'a' ajustement en bloc, glisser un point pour le bouger, "
                    "'r' recalibrer, 'q' sauver et suivant")
            TkPairPicker(_load_cam(path), layer, out, pairs=(uv, sp), horizon=m2["horizon"],
                         model=model_i, z_plane=args.plane_z, refit=refit, meta=m2)

    # --- calibration image par image : SEULE la pose bouge, les internes sont figés ---
    if ref_model is None:
        print("\n[track] pas de --model : aucune calibration lancée (seuls les fichiers de paires "
              "sont écrits). Donnez --model cam2.json pour calibrer chaque image.")
        return
    intr = {n: getattr(ref_model, n) for n in calib.INTR_NAMES}   # f, cx, cy, k1..k3, p1, p2
    print("\n[track] calibration par image — internes figés : " +
          ", ".join(f"{k}={v:.5g}" for k, v in intr.items() if v) + f" ; libres : {free}")
    print(f"{'image':>26} {'n':>3} {'med px':>7} {'med m':>6} {'Δyaw':>7} {'Δpitch':>7} {'Δroll':>7} "
          f"{'Δpos m':>7} {'Δh m':>6}")
    models, results = [], []
    for path, out in outs:
        uv, sp, m2 = gui.load_pairs(out)
        if len(uv) < 4:
            print(f"{os.path.basename(path):>26} {len(uv):>3}  ignorée : il faut au moins 4 paires")
            continue
        ground = layer.pixel_to_ground(sp)
        m, _ = refit(uv, sp, m2["horizon"])
        inl = calib.robust_inliers(m, ground, uv, args.plane_z)
        e_px, e_m, _ = calib.errors(m, ground, uv, args.plane_z)
        mdir = args.out_dir or os.path.dirname(out) or "."
        os.makedirs(mdir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(path))[0]
        mjson = os.path.join(mdir, stem + ".json")
        if os.path.abspath(mjson) == os.path.abspath(args.model):
            mjson = os.path.join(mdir, stem + "_track.json")
            print(f"[track] {stem}.json est le modèle de référence : modèle de cette image "
                  f"écrit dans {mjson} pour ne pas l'écraser")
        save_model(m, mjson, layer, extra=dict(source_image=path, pairs=out,
                                             intrinsics_from=args.model))
        d = np.hypot(m.Xc - ref_model.Xc, m.Yc - ref_model.Yc)
        def dang(a, b):
            return (a - b + 180) % 360 - 180
        print(f"{os.path.basename(path):>26} {inl.sum():>3} {np.median(e_px[inl]):>7.1f} "
              f"{np.median(e_m[inl]):>6.2f} {dang(m.yaw, ref_model.yaw):>+7.3f} "
              f"{dang(m.pitch, ref_model.pitch):>+7.3f} {dang(m.roll, ref_model.roll):>+7.3f} "
              f"{d:>7.2f} {m.Zc - ref_model.Zc:>+6.2f}")
        models.append(m); results.append((path, mjson))
    if layer.has_crs:
        gj = os.path.join(args.out_dir or ".", "track_cameras.geojson")
        save_geojson(gj, models, layer, [os.path.basename(p) for p, _ in results], args.plane_z)
    print(f"[track] {len(models)} modèle(s) écrit(s) (un par image), internes identiques à {args.model}")


def cmd_joint(args):
    free_intr = [n for n in args.free_intr.split(",") if n]
    free_group = [n for n in args.free_group.split(",") if n]
    free_pose = [n for n in (args.free_pose or "").split(",") if n]
    if not free_pose:
        free_pose = ["yaw", "pitch", "roll"] if free_group else list(calib.POSE_NAMES)
    dup = set(free_group) & set(free_pose)
    if dup:
        sys.exit(f"{sorted(dup)} sont à la fois dans --free-group et --free-pose : choisissez.")
    sites, cams, layers, uvs, spxs, outs, gnames = [], [], [], [], [], [], []
    w = h = None

    # --- liste unifiée des images à traiter ---
    specs = []
    for spec in (args.site or []):
        if len(spec) not in (3, 5):
            sys.exit("--site CAM COUCHE PAIRS [LAT LON]")
        specs.append(list(spec))
    for group in (args.pairs or []):        # --pairs accepte un glob : tout vient des métadonnées
        for pj in group:
            if not os.path.exists(pj):
                sys.exit(f"fichier de paires introuvable : {pj}")
            with open(pj) as fh:
                md = json.load(fh)
            stem = os.path.splitext(os.path.basename(pj))[0].replace("_pairs", "")
            campath = md.get("image")
            if args.cam_of:
                import glob as _glob
                pat = args.cam_of
                if "{stem}" not in pat:                   # dossier : on cherche l'extension
                    pat = os.path.join(pat, "{stem}.*")
                hits = sorted(_glob.glob(pat.format(stem=stem)))
                hits = [f for f in hits if os.path.splitext(f)[1].lower()
                        in (".jpg", ".jpeg", ".png", ".tif", ".tiff")]
                if not hits:
                    sys.exit(f"{pj} : aucune image pour '{pat.format(stem=stem)}'")
                campath = hits[0]
            layerpath = args.layer or md.get("layer_image") or md.get("sat_image")
            if not campath or not os.path.exists(campath):
                sys.exit(f"{pj} : image caméra introuvable ({campath!r}). Ce fichier de paires "
                         f"ne mémorise pas son image ; ajoutez --cam-of DOSSIER (les images y sont "
                         f"cherchées sous le nom '{stem}.*') ou --cam-of 'dossier/{{stem}}.jpg'.")
            if not layerpath or not os.path.exists(layerpath):
                sys.exit(f"{pj} : couche de référence introuvable ({layerpath!r}). Précisez --layer.")
            specs.append([campath, layerpath, pj])
    if not specs:
        sys.exit("Aucune image : donnez --site ou --pairs.")
    args.site = specs                        # le reste du code travaille sur cette liste

    for spec in specs:
        cam = _load_cam(spec[0])
        if w is None:
            h, w = cam.shape[:2]
        elif cam.shape[:2] != (h, w):
            sys.exit(f"{spec[0]} : taille {cam.shape[1]}x{cam.shape[0]} != {w}x{h} — pas la même caméra ?")
        layer = _load_layer(args, path=spec[1])
        uv, layer_px, meta = gui.load_pairs(spec[2])
        ground = layer.pixel_to_ground(layer_px)
        priors = {}
        if len(spec) == 5:
            X, Y = layer.latlon_to_ground(float(spec[3]), float(spec[4]))
            priors["Xc"] = (X, args.prior_sigma); priors["Yc"] = (Y, args.prior_sigma)
        if args.prior_h:
            hv, hs = (args.prior_h.split(",") + [str(args.prior_sigma)])[:2]
            priors["Zc"] = (float(hv), float(hs))
        sites.append(dict(ground=ground, uv=uv, horizon=meta["horizon"] if args.horizon_weight > 0 else None,
                          horizon_w=args.horizon_weight, priors=priors, z_plane=args.plane_z))
        cams.append(cam); layers.append(layer); uvs.append(uv); spxs.append(layer_px)
        outs.append(os.path.splitext(spec[2])[0].replace("_pairs", "") + "_joint.json")
        # groupe = caméra : image de référence du transport, sinon dossier du fichier de paires,
        # sinon l'image elle-même
        gnames.append(meta.get("from_image") or meta.get("from_pairs")
                      or os.path.basename(os.path.dirname(os.path.abspath(spec[2]))) or spec[0])
        print(f"[joint] image {len(sites)-1} : {spec[0]}  {len(uv)} paires, {len(meta['horizon'])} pts horizon, "
              f"GSD {layer.gsd():.2f}")
    bounds = {}
    for b in args.bound or []:
        n, lo, hi = b.split(","); bounds[n] = (float(lo), float(hi))

    # --- groupes (une caméra = un groupe, position commune à ses images) ---
    if args.group:
        if len(args.group) != len(sites):
            sys.exit(f"{len(args.group)} --group pour {len(sites)} --site")
        gnames = list(args.group)
    labels = sorted(set(gnames))
    groups = [labels.index(g) for g in gnames]
    if free_group:
        print(f"\n[joint] {len(labels)} caméra(s) pour {len(sites)} image(s) — "
              f"{free_group} partagé(s) par caméra, {free_pose} par image")
        for k, lab in enumerate(labels):
            print(f"   caméra {k} « {os.path.basename(str(lab))} » : "
                  f"{sum(1 for g in groups if g == k)} image(s)")

    kw = dict(free_intr=free_intr, free_pose=free_pose, free_group=free_group, groups=groups,
              prior_px=args.prior_px, bounds=bounds, f_scale=args.f_scale)

    models, res = calib.fit_joint(sites, w, h, **kw)
    print("\n=== INTERNES PARTAGÉS ===")
    m0 = models[0]
    print(f"f={m0.f:.1f}px  cx,cy=({m0.cx:.1f},{m0.cy:.1f})  k=({m0.k1:.4f}, {m0.k2:.4f}, {m0.k3:.4f})  "
          f"p=({m0.p1:.4f}, {m0.p2:.4f})   champ horizontal ≈ {2*np.degrees(np.arctan(w/(2*m0.f))):.1f}°")
    if free_group:
        print("\n=== POSITION PAR CAMÉRA (commune à ses images) ===")
        for k, lab in enumerate(labels):
            m = models[groups.index(k)]
            line = (f"  caméra {k} « {os.path.basename(str(lab))} » : "
                    f"X={m.Xc:.2f} Y={m.Yc:.2f} h={m.Zc:.2f} m")
            if layers[groups.index(k)].has_crs:
                lat, lon = layers[groups.index(k)].ground_to_latlon(m.Xc, m.Yc)
                line += f"   lat={lat:.6f} lon={lon:.6f}"
            print(line)
        print("\n=== ANGLES PAR IMAGE (écart à la moyenne de sa caméra) ===")
        print(f"{'image':>30} {'cam':>4} {'n':>4} {'med px':>7} {'med m':>6} "
              f"{'Δyaw':>8} {'Δpitch':>8} {'Δroll':>8}")
        for k in range(len(labels)):
            idx = [i for i, g in enumerate(groups) if g == k]
            ref_ang = np.mean([[models[i].yaw, models[i].pitch, models[i].roll] for i in idx], axis=0)
            for i in idx:
                m, s = models[i], sites[i]
                e_px, e_m, _ = calib.errors(m, s["ground"], s["uv"], args.plane_z)
                inl = s["inl"]
                print(f"{os.path.basename(args.site[i][0]):>30} {k:>4} {inl.sum():>4} "
                      f"{np.median(e_px[inl]):>7.1f} {np.median(e_m[inl]):>6.2f} "
                      f"{m.yaw - ref_ang[0]:>+8.3f} {m.pitch - ref_ang[1]:>+8.3f} "
                      f"{m.roll - ref_ang[2]:>+8.3f}")

    for i, (m, s) in enumerate(zip(models, sites)):
        if args.verbose:
            print(f"\n=== image {i} : {os.path.basename(args.site[i][0])} ===")
            print(calib.report(m, s["ground"], s["uv"], s["inl"], args.plane_z, horizon=s.get("horizon")))
        save_model(m, outs[i], layers[i])
    if layers[0].has_crs and len(set(layer.path for layer in layers)) == 1:
        save_geojson(os.path.splitext(args.out)[0] + "_cameras.geojson", models, layers[0],
                     [os.path.basename(spec[0]) for spec in args.site], args.plane_z)
    elif layers[0].has_crs:
        for i, (m, layer_i, spec) in enumerate(zip(models, layers, args.site)):
            save_geojson(os.path.splitext(outs[i])[0] + ".geojson", [m], layer_i,
                         [os.path.basename(spec[0])], args.plane_z)
    # --- un fichier par caméra : internes + position + toutes les images avec leur fenêtre ---
    moves = tw.read_moves(args.moves) if args.moves else {}
    if args.moves:
        print("\n[joint] mouvements lus : " +
              ", ".join(f"{k} ({len(v)})" for k, v in sorted(moves.items())))
    outdir = args.out_dir or os.path.dirname(os.path.abspath(args.out)) or "."
    os.makedirs(outdir, exist_ok=True)
    cam_files = []
    for k, lab in enumerate(labels):
        idx = [i for i, g in enumerate(groups) if g == k]
        aois = [tw.parse_name(specs[i][0])[0] for i in idx]
        aois = [a for a in aois if a]
        aoi = max(set(aois), key=aois.count) if aois else \
            re.sub(r"[^A-Za-z0-9]+", "", os.path.splitext(os.path.basename(str(lab)))[0]) or f"cam{k}"
        m0k, layerk = models[idx[0]], layers[idx[0]]
        doc = dict(camera=aoi, n_images=len(idx), plane_z=args.plane_z,
                   intrinsics={n: getattr(m0k, n) for n in ["w", "h"] + list(calib.INTR_NAMES)},
                   position=dict(Xc=m0k.Xc, Yc=m0k.Yc, Zc=m0k.Zc),
                   shared=dict(intrinsics=free_intr, per_camera=free_group, per_image=free_pose),
                   images=[])
        if layerk.has_crs:
            lat, lon = layerk.ground_to_latlon(m0k.Xc, m0k.Yc)
            doc["position"].update(lat=round(lat, 8), lon=round(lon, 8),
                                   crs_xy=str(layerk.metric_crs), crs_xy_epsg=layerk.metric_crs.to_epsg())
        for i in idx:
            m, s = models[i], sites[i]
            e_px, e_m, _ = calib.errors(m, s["ground"], s["uv"], args.plane_z)
            inl = s["inl"]
            a_i, dt_i = tw.parse_name(specs[i][0])
            start, end, ivn = tw.window_for(moves, a_i or aoi, dt_i)
            doc["images"].append(dict(
                image=specs[i][0], pairs=specs[i][2], model=outs[i],
                datetime=tw.fmt(dt_i), valid_from=tw.fmt(start), valid_to=tw.fmt(end),
                interval=ivn,
                yaw=round(m.yaw, 5), pitch=round(m.pitch, 5), roll=round(m.roll, 5),
                Xc=m.Xc, Yc=m.Yc, Zc=m.Zc,
                n_points=int(inl.sum()), n_points_total=int(len(inl)),
                median_px=round(float(np.median(e_px[inl])), 2),
                median_m=round(float(np.median(e_m[inl])), 3),
                horizon_points=int(len(s["horizon"]) if s.get("horizon") is not None else 0)))
        doc["images"].sort(key=lambda d: (d["datetime"] or ""))
        fn = os.path.join(outdir, f"cam{aoi}_joint.json")
        with open(fn, "w") as fh:
            json.dump(doc, fh, indent=2, ensure_ascii=False)
        cam_files.append(fn)
        miss = [d["image"] for d in doc["images"] if d["interval"] is None]
        print(f"[joint] {fn} — {len(idx)} image(s)" +
              (f", {len(miss)} sans fenêtre temporelle (nom non daté ou zone absente du CSV)"
               if miss and args.moves else ""))

    intr = {n: getattr(m0, n) for n in calib.INTR_NAMES}
    intr.update(w=w, h=h, free_intr=free_intr, free_group=free_group, free_pose=free_pose,
                cameras=[os.path.basename(f) for f in cam_files])
    with open(args.out, "w") as fh:
        json.dump(intr, fh, indent=2)
    print(f"\n[joint] internes sauvés : {args.out} ; poses par site : {outs}")
    print("[joint] pour un nouveau site : calib --set " + ",".join(f"{n}={getattr(m0, n):.5g}" for n in free_intr))

    # figures : une par site + une vue groupée si les sites partagent la couche de référence
    if args.fig:
        import matplotlib.pyplot as plt
        base, ext = os.path.splitext(args.fig)
        ext = ext or ".png"
        for i, (m, s) in enumerate(zip(models, sites)):
            fig = gui.plot_residuals(cams[i], layers[i], m, uvs[i], spxs[i], s["inl"], args.plane_z,
                                     out=f"{base}_site{i}{ext}", show=False,
                                     horizon=s.get("horizon"), grid_step_m=args.grid,
                                     grid_align=args.grid_align)
            plt.close(fig)
        if len(set(layer.path for layer in layers)) == 1:
            names = [os.path.basename(spec[0]) for spec in args.site]
            fig = gui.plot_overview(layers[0], models, uvs, spxs, [s["inl"] for s in sites],
                                    args.plane_z, out=f"{base}_groupe{ext}", labels=names)
            plt.close(fig)
        else:
            print("[joint] vue groupée ignorée : les sites n'utilisent pas la même couche de référence")
    if args.cross and len(sites) >= 3:
        print("\n=== VALIDATION CROISÉE PAR SITE (internes appris sur les autres) ===")
        cv = calib.cross_validate_sites(sites, w, h, **kw)
        for i, (e_px, e_m, intr_i) in enumerate(cv):
            print(f"  site {i} : médiane {e_px:6.1f} px  {e_m:5.2f} m   internes sans lui : " +
                  ", ".join(f"{n}={v:.4g}" for n, v in intr_i.items()))
        print("  -> si ces erreurs sont proches de celles de l'ajustement joint, les internes généralisent.")


def cmd_fetch(args):
    from . import fetch as ft
    try:
        if args.list is not None:
            names = ft.list_layers(args.url, args.list or None)
            print("\n".join(names) if names else "aucune couche ne correspond")
            return
        given = [o for o, v in (("--zone", args.zone), ("--like", args.like), ("--bbox", args.bbox),
                                ("--center", args.center)) if v]
        if len(given) != 1:
            sys.exit("Donnez la zone par une seule option : --zone POLYGONE.geojson, --like RASTER, "
                     "--bbox LON_MIN,LAT_MIN,LON_MAX,LAT_MAX ou --center LAT,LON --size METRES")
        if args.zone:
            from .zone import Zone, ZoneError
            try:
                bbox = Zone.load(args.zone).bbox
            except ZoneError as e:
                sys.exit(f"[fetch] {e}")
        elif args.like:
            bbox = ft.bbox_like(args.like)
        elif args.bbox:
            try:
                bbox = tuple(float(v) for v in args.bbox.split(","))
                assert len(bbox) == 4
            except (ValueError, AssertionError):
                sys.exit(f"--bbox : quatre nombres lon_min,lat_min,lon_max,lat_max attendus, reçu {args.bbox!r}")
        else:
            lat, lon = _pair(args.center, "--center LAT,LON")
            try:
                size = [float(v) for v in args.size.split(",")]
                assert len(size) in (1, 2) and min(size) > 0
            except (ValueError, AssertionError):
                sys.exit(f"--size : largeur[,hauteur] en mètres attendus, reçu {args.size!r}")
            bbox = ft.bbox_around(lat, lon, *size)

        if args.all is not None:                       # toutes les couches d'une sélection
            if not args.out_dir:
                sys.exit("--all écrit plusieurs fichiers : donnez --out-dir DOSSIER")
            results = ft.fetch_all(args.out_dir, bbox, selection=args.all, res=args.res, url=args.url,
                                   crs=args.crs, fmt=args.format, margin=args.margin,
                                   preview_only=args.preview_only, overwrite=args.overwrite,
                                   native=args.native, native_max=args.native_max)
            print(f"\n[fetch] bilan — {len(results)} couche(s) examinée(s)")
            order = ("téléchargée", "déjà là", "aperçu", "doublon", "trop grossière", "échec", "refusée",
                     "vide", "hors zone")
            for status in order:
                rows = [r for r in results if r["status"] == status]
                if not rows:
                    continue
                if status in ("vide", "hors zone"):
                    print(f"  {status:<12} {len(rows)} couche(s) sans image sur la zone")
                    continue
                for r in rows:
                    where = os.path.basename(r["path"]) if r["path"] else ""
                    print(f"  {status:<12} {r['layer']:<52} {where}  {r['detail']}")
            if any(r["status"] in ("téléchargée", "déjà là", "aperçu") for r in results) and args.url == ft.IGN_WMS:
                print(f"[fetch] source à créditer : {ft.IGN_CREDIT}")
            return

        if not args.out:
            sys.exit("--out est obligatoire (fichier .tif à écrire), ou --all avec --out-dir")
        root, ext = os.path.splitext(args.out)
        out = root + (ext or ".tif")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        got = ft.fetch(out, bbox, res=args.res, url=args.url, wms_layer=args.wms_layer, crs=args.crs,
                       fmt=args.format, margin=args.margin, native=args.native)
    except ft.FetchError as e:
        sys.exit(f"[fetch] {e}")
    use = got["shade"] or out
    print(f"[fetch] {out} écrit ({got['width']}x{got['height']} px, {os.path.getsize(out) / 1e6:.0f} Mo) "
          f"— à utiliser avec --layer {use}")
    if args.url == ft.IGN_WMS:
        print(f"[fetch] source à créditer : {ft.IGN_CREDIT}")


def cmd_relayer(args):
    """Convertit des fichiers de paires d'une couche de référence vers une autre : les points
    gardent leur position au sol, seuls leurs pixels de couche changent."""
    if not args.out and not args.out_dir:
        sys.exit("Donnez --out (un seul fichier) ou --out-dir (plusieurs fichiers)")
    if args.out and len(args.pairs) > 1:
        sys.exit("--out ne vaut que pour un seul fichier de paires ; utilisez --out-dir")
    try:
        src = GeoLayer(getattr(args, "from"), gsd=None)
        dst = GeoLayer(args.to, gsd=None, metric_crs=src.metric_crs)
    except (FileNotFoundError, ValueError) as e:
        sys.exit(f"Couche de référence : {e}")
    if not (src.has_crs and dst.has_crs):
        sys.exit("[relayer] les deux couches doivent être géoréférencées avec un CRS")
    for pj in args.pairs:
        uv, px, meta = gui.load_pairs(pj)
        new_px = dst.ground_to_pixel(src.pixel_to_ground(px))
        outside = int(((new_px[:, 0] < 0) | (new_px[:, 0] > dst.w) | (new_px[:, 1] < 0) | (new_px[:, 1] > dst.h)).sum())
        out = args.out or os.path.join(args.out_dir, os.path.basename(pj))
        if os.path.abspath(out) == os.path.abspath(pj):
            sys.exit(f"[relayer] {out} : refus d'écraser le fichier d'origine, choisissez un autre dossier")
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        keep = {k: v for k, v in meta.items() if k not in ("pairs", "horizon", "layer_image")}
        keep.update(layer_image=os.path.abspath(args.to), converted_from_layer=os.path.abspath(getattr(args, "from")))
        gui.save_pairs(out, uv, new_px, keep, meta["horizon"])
        print(f"[relayer] {pj} -> {out} : {len(uv)} paires"
              + (f", dont {outside} hors de la nouvelle couche" if outside else ""))
    print("[relayer] les deux couches n'ont pas exactement le même calage : vérifiez les points avec "
          "`pick` sur la nouvelle couche, glissez ceux qui sont décalés, puis recalibrez")


def cmd_init(args):
    """Prépare un projet à partir d'un dossier d'images et du polygone de la zone."""
    from . import fetch as ft
    from .project import ProjectError, create
    from .zone import Zone, ZoneError
    try:
        proj = create(args.project, args.images, args.zone, layer=args.layer, ref=args.ref,
                      plane_z=args.plane_z, res=args.res, margin=args.margin, url=args.url,
                      wms_layer=args.wms_layer, native=args.native)
    except (ProjectError, ZoneError) as e:
        sys.exit(f"[init] {e}")
    if args.gsd:
        proj.data["gsd"] = args.gsd
        proj.save()
    if args.layer:                                    # couche fournie : couvre-t-elle la zone ?
        try:
            lon0, lat0, lon1, lat1 = ft.bbox_like(proj.layer)
            if proj.zone:
                z = Zone.load(proj.zone).bbox
                if z[2] < lon0 or z[0] > lon1 or z[3] < lat0 or z[1] > lat1:
                    sys.exit(f"[init] la zone est entièrement hors de la couche {proj.layer} : "
                             f"vérifiez que les deux fichiers décrivent le même endroit")
                if z[0] < lon0 or z[1] < lat0 or z[2] > lon1 or z[3] > lat1:
                    print("[init] ATTENTION : la zone dépasse de la couche de référence ; la partie qui "
                          "dépasse ne sera pas projetée")
        except ft.FetchError as e:
            if not args.gsd:
                sys.exit(f"[init] {e}\nSi cette couche est une simple image, donnez sa résolution avec --gsd "
                         f"(m/pixel) ; sans géoréférencement, pas de coordonnées ni de découpe sur la zone.")
    print(f"[init] projet prêt : {proj.root}")
    print(f"[init] couche de référence : {proj.layer}")
    print(f"""
Étapes suivantes
  1. Pointer 20 à 40 points communs à l'image de référence et à la couche, au niveau du plan
     (sol plat, surface de l'eau), bien répartis dans l'image :
         cam2world pick --project {args.project}
  2. Calibrer la caméra et contrôler la figure produite :
         cam2world calib --project {args.project}
  3. Projeter toutes les images du dossier, découpées sur la zone :
         cam2world apply --project {args.project}
À tout moment : cam2world status --project {args.project}""")


def cmd_status(args):
    from .project import Project, ProjectError
    try:
        proj = Project.load(args.project)
        steps, nxt = proj.status()
    except ProjectError as e:
        sys.exit(str(e))
    print(f"Projet {proj.root}")
    for name, done, detail in steps:
        print(f"  [{'x' if done else ' '}] {name:<20} {detail}")
    print(f"\nProchaine étape : {nxt}" if nxt else "\nTout est fait : les images projetées sont dans "
          + proj.ortho_dir)


def cmd_apply(args):
    """Applique la calibration à toutes les images du projet : suit les petits mouvements de la
    caméra d'une image à l'autre, ajuste la pose de chaque image, puis projette chaque image
    vue de dessus, découpée sur la zone."""
    from .project import Project, ProjectError
    try:
        proj = Project.load(args.project)
        images, other = proj.images()
    except ProjectError as e:
        sys.exit(str(e))
    if not os.path.exists(proj.pairs) or not os.path.exists(proj.model):
        sys.exit(f"[apply] le projet n'est pas encore calibré. Faites d'abord :\n"
                 f"  cam2world pick --project {args.project}\n  cam2world calib --project {args.project}")
    if not images:
        sys.exit(f"[apply] aucune image dans {proj.images_dir}")
    if other:
        print(f"[apply] {len(other)} image(s) ignorée(s), d'une autre taille que l'image de référence")
    os.makedirs(proj.per_image_dir, exist_ok=True)

    # un pointage ou une calibration refaits rendent caducs les fichiers par image déjà écrits
    newest = max(os.path.getmtime(proj.pairs), os.path.getmtime(proj.model))

    def stale(path):
        return os.path.exists(path) and os.path.getmtime(path) < newest
    old = [os.path.join(proj.per_image_dir, n) for n in os.listdir(proj.per_image_dir) if n.endswith("_pairs.json")]
    old = [p for p in old if stale(p)]
    if old and not args.keep_pairs:
        print(f"[apply] la référence a changé : {len(old)} fichier(s) de paires par image sont recalculés "
              f"(--keep-pairs pour les garder)")
        for p in old:
            os.remove(p)

    gsd = proj.data.get("gsd")
    targs = ["track", "--ref", proj.ref_image, "--ref-pairs", proj.pairs, "--cam", *images,
             "--model", proj.model, "--layer", proj.layer, "--out-dir", proj.per_image_dir,
             "--mode", args.mode, "--free", args.free, "--plane-z", str(proj.plane_z)]
    if gsd:
        targs += ["--gsd", str(gsd)]
    cmd_track(build_parser().parse_args(targs))
    if args.no_ortho:
        return

    layer = GeoLayer(proj.layer, gsd=gsd, metric_crs=_model_crs(proj.model))
    roi, zone_mask = _zone_window(proj.zone, layer) if proj.zone and layer.has_crs else (None, None)
    ext = ".tif" if layer.georeferenced else ".png"
    os.makedirs(proj.ortho_dir, exist_ok=True)
    print(f"\n[apply] projection de {len(images)} image(s) dans {proj.ortho_dir}"
          + (" — découpées sur la zone" if zone_mask is not None else ""))
    done, kept, covers = 0, 0, []
    for path in images:
        mpath = proj.image_model(path)
        name = os.path.basename(path)
        if not mpath:
            print(f"  {name:<40} pas de modèle (trop peu de points) : ignorée")
            continue
        out = proj.ortho_path(path, ext)
        if os.path.exists(out) and not stale(out) and not args.overwrite:
            kept += 1
            continue
        try:
            ortho, mask, _, cover = project_image(_load_cam(path), CameraModel.load(mpath), layer, proj.plane_z,
                                                  args.max_dist, roi, zone_mask)
            _write_projection(layer, out, ortho, mask, roi)
        except (ValueError, OSError) as e:
            print(f"  {name:<40} échec : {e}")
            continue
        done += 1
        covers.append(cover)
        print(f"  {name:<40} -> {os.path.basename(out)}   {cover * 100:5.1f}% "
              + ("de la zone" if zone_mask is not None else "de la couche"))
    print(f"[apply] {done} image(s) projetée(s)" + (f", {kept} déjà faite(s) (--overwrite pour les refaire)" if kept else "")
          + (f" ; couverture moyenne {100 * float(np.mean(covers)):.0f}%" if covers else ""))
    if covers and zone_mask is not None and float(np.mean(covers)) < 0.05:
        print("[apply] ATTENTION : presque rien de la zone n'est dans le champ projeté. Vérifiez le polygone, "
              "la calibration, ou augmentez --max-dist.")


def cmd_map(args):
    proj = _resolve(args, ("layer",))
    _project_model(proj, args)
    if not args.model:
        sys.exit("Option manquante : --model (ou un projet déjà calibré)")
    layer = _load_layer(args, args.model)
    model = CameraModel.load(args.model)
    uv = np.array([list(map(float, s.split(","))) for s in args.uv])
    P, ok = model.image_to_ground(uv, args.plane_z)
    px = layer.ground_to_pixel(P[:, :2])
    for i in range(len(uv)):
        if not ok[i]:
            print(f"{uv[i]} -> au-dessus de l'horizon / hors plan")
            continue
        s = f"cam {uv[i]} -> sol X={P[i,0]:.2f} Y={P[i,1]:.2f}  couche px=({px[i,0]:.1f}, {px[i,1]:.1f})"
        if layer.has_crs:
            lat, lon = layer.ground_to_latlon(P[i, 0], P[i, 1])
            s += f"  lat={lat:.6f} lon={lon:.6f}"
        print(s)


def build_parser():
    ap = argparse.ArgumentParser(prog="cam2world", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, cam=True):
        p.add_argument("--project", default=None, metavar="DOSSIER",
                       help="dossier de projet (voir `init`) : fournit l'image de référence, la couche, "
                            "les paires et le modèle, qu'il n'y a alors plus besoin de préciser")
        if cam:
            p.add_argument("--cam", default=None, help="image caméra (défaut avec --project : l'image de référence)")
        p.add_argument("--layer", "--sat", dest="layer", default=None,
                       help="couche de référence géoréférencée : image satellite ou aérienne, "
                            "orthophoto drone, carte... (GeoTIFF, JP2, VRT, PNG + fichier monde). "
                            "--sat est l'ancien nom de cette option")
        p.add_argument("--gsd", type=float, default=None, help="m/pixel si la couche n'est pas géoréférencée")
        p.add_argument("--plane-z", type=float, default=None,
                       help="altitude du plan de référence (marée) dans le repère sol, m (défaut 0)")

    p = sub.add_parser("init", help="préparer un projet : dossier d'images + polygone de la zone")
    p.add_argument("--images", required=True, metavar="DOSSIER", help="dossier des images de la caméra")
    p.add_argument("--zone", default=None, metavar="POLYGONE",
                   help="polygone de la zone photographiée (GeoJSON ; Shapefile ou GeoPackage si fiona est installé)")
    p.add_argument("--project", required=True, metavar="DOSSIER", help="dossier de projet à créer")
    p.add_argument("--layer", "--sat", dest="layer", default=None,
                   help="votre propre couche de référence géoréférencée ; sans elle, les photographies "
                        "aériennes de l'IGN sont téléchargées sur la zone (France)")
    p.add_argument("--ref", default=None, metavar="IMAGE",
                   help="image de référence, sur laquelle on pointera (défaut : la première du dossier)")
    p.add_argument("--plane-z", type=float, default=0.0, help="altitude du plan de référence, m (défaut 0)")
    p.add_argument("--gsd", type=float, default=None, help="m/pixel si --layer n'est pas géoréférencée")
    p.add_argument("--margin", type=float, default=100.0,
                   help="marge téléchargée autour de la zone, m (défaut 100) : il faut des repères fixes à pointer")
    p.add_argument("--res", type=float, default=0.2, help="résolution de la couche téléchargée, m/pixel")
    p.add_argument("--url", default=None, help="autre service WMS que celui de l'IGN")
    p.add_argument("--wms-layer", default=None, help="autre couche du service (voir `fetch --list`)")
    p.add_argument("--native", action="store_true", help="couche sur sa grille d'origine (voir `fetch`)")
    p.set_defaults(func=cmd_init)

    p = sub.add_parser("status", help="où en est un projet, et quelle est la prochaine commande")
    p.add_argument("--project", required=True, metavar="DOSSIER")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("apply", help="projeter toutes les images d'un projet, découpées sur la zone")
    p.add_argument("--project", required=True, metavar="DOSSIER")
    p.add_argument("--mode", choices=["translation", "similarity", "affine", "homography"], default="similarity",
                   help="mouvement de la caméra toléré d'une image à l'autre (défaut : similarity)")
    p.add_argument("--free", default="Xc,Yc,Zc,yaw,pitch,roll",
                   help="paramètres de pose réajustés pour chaque image ; yaw,pitch,roll si la caméra ne "
                        "fait que tourner sur son support")
    p.add_argument("--max-dist", type=float, default=None, help="distance max projetée depuis la caméra, m")
    p.add_argument("--overwrite", action="store_true", help="refaire les projections déjà présentes")
    p.add_argument("--keep-pairs", action="store_true",
                   help="garder les paires par image déjà écrites même si la référence a changé")
    p.add_argument("--no-ortho", action="store_true", help="s'arrêter aux modèles par image, sans projeter")
    p.set_defaults(func=cmd_apply)

    p = sub.add_parser("pick", help="pointer les paires (interface)")
    common(p)
    p.add_argument("--pairs", default=None, help="fichier JSON de paires (créé/complété)")
    p.add_argument("--model", default=None, help="modèle existant pour afficher la prédiction")
    p.add_argument("--ui", choices=["tk", "mpl"], default="tk", help="interface : tkinter (défaut) ou matplotlib")
    p.set_defaults(func=cmd_pick)

    p = sub.add_parser("calib", help="estimer le modèle")
    common(p)
    p.add_argument("--pairs", default=None)
    p.add_argument("--out", default=None, help="modèle JSON de sortie")
    p.add_argument("--init", default=None, help="ton fichier legacy {intrinsics,extrinsics,georeference}")
    p.add_argument("--model-init", default=None, help="modèle cam2world existant comme init")
    p.add_argument("--cam-px", default=None, help="col,row de la caméra sur la couche (si elle n'a pas de CRS)")
    p.add_argument("--f0", type=float, default=None, help="focale a priori (px) pour l'init auto")
    p.add_argument("--free", default=",".join(calib.DEFAULT_FREE),
                   help="paramètres à estimer, séparés par des virgules")
    p.add_argument("--ransac-px", type=float, default=50.0)
    p.add_argument("--f-scale", type=float, default=5.0, help="échelle robuste (px)")
    p.add_argument("--loo", action="store_true", help="validation leave-one-out")
    p.add_argument("--compare-dist", action="store_true", help="comparer les modèles de distorsion")
    p.add_argument("--fig", default=None, help="sauver la figure des résidus")
    p.add_argument("--grid", type=float, default=None, help="pas de la grille sol (m) sur la figure")
    p.add_argument("--grid-align", choices=["cam", "north"], default="cam", help="orientation de la grille")
    p.add_argument("--horizon-weight", type=float, default=1.0,
                   help="poids des points d'horizon (0 = ignorer)")
    p.add_argument("--prior-pos", default=None, metavar="COL,ROW",
                   help="position a priori de la caméra en pixels de la couche de référence")
    p.add_argument("--prior-latlon", default=None, metavar="LAT,LON",
                   help="position a priori de la caméra en degrés WGS84 (couche géoréférencée)")
    p.add_argument("--prior-xy", default=None, metavar="X,Y",
                   help="position a priori de la caméra en mètres dans le repère sol")
    p.add_argument("--prior-sigma", type=float, default=10.0, help="incertitude position/hauteur (m)")
    p.add_argument("--prior-h", default=None, help="hauteur a priori 'h' ou 'h,sigma' (m)")
    p.add_argument("--prior-f", default=None, help="focale a priori 'f' ou 'f,sigma' (px)")
    p.add_argument("--set", default=None, metavar="NOM=VAL,...",
                   help="imposer des paramètres, ex. --set f=8026,k1=-0.32 (retirés de --free)")
    p.add_argument("--bound", action="append", default=None, metavar="NOM,MIN,MAX",
                   help="borne dure sur un paramètre, répétable (ex. --bound Zc,0.5,50)")
    p.add_argument("--prior-px", type=float, default=20.0,
                   help="poids : un écart d'un sigma coûte autant que cette erreur en pixels")
    p.add_argument("--verbose", action="store_true")
    p.set_defaults(func=cmd_calib)

    p = sub.add_parser("viz", help="figure résidus + empreinte")
    common(p)
    p.add_argument("--pairs", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--max-dist", type=float, default=None)
    p.add_argument("--grid", type=float, default=None, help="pas de la grille sol (m)")
    p.add_argument("--grid-align", choices=["cam", "north"], default="cam")
    p.add_argument("--no-show", action="store_true")
    p.set_defaults(func=cmd_viz)

    p = sub.add_parser("ortho", help="projeter la photo sur la couche de référence")
    common(p)
    p.add_argument("--model", default=None)
    p.add_argument("--out", default=None,
                   help="image de sortie ; en .tif elle est écrite en GeoTIFF géoréférencé")
    p.add_argument("--zone", default=None, metavar="POLYGONE",
                   help="découper la projection sur ce polygone (GeoJSON)")
    p.add_argument("--max-dist", type=float, default=None, help="distance max au sol (m)")
    p.add_argument("--roi", default=None, help="col0,row0,col1,row1 en pixels de la couche")
    p.add_argument("--alpha", type=float, default=0.6)
    p.set_defaults(func=cmd_ortho)

    p = sub.add_parser("track", help="transporter les paires d'une image vers d'autres images de la même zone")
    p.add_argument("--ref", required=True, help="image de référence (celle des paires existantes)")
    p.add_argument("--ref-pairs", required=True, help="fichier de paires de la référence")
    p.add_argument("--cam", nargs="+", required=True, help="images cibles")
    p.add_argument("--mode", choices=["translation", "similarity", "affine", "homography"],
                   default="similarity", help="modèle de déplacement image->image")
    p.add_argument("--ransac-px", type=float, default=3.0)
    p.add_argument("--out-pattern", default="{stem}_pairs.json")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--overwrite", action="store_true",
                   help="réécraser les fichiers de paires existants (par défaut ils sont repris)")
    p.add_argument("--edit", action="store_true",
                   help="ouvrir chaque résultat dans l'interface pour vérifier/retoucher")
    p.add_argument("--layer", "--sat", dest="layer", default=None,
                   help="couche de référence pour --edit (par défaut : celle du fichier de paires)")
    p.add_argument("--model", default=None,
                   help="modèle de référence : fournit les internes (FIGÉS) et calibre chaque image")
    p.add_argument("--free", default="Xc,Yc,Zc,yaw,pitch,roll",
                   help="paramètres de pose réestimés par image (internes interdits). "
                        "Support rigide qui ne fait que tourner : yaw,pitch,roll")
    p.add_argument("--prior-sigma", type=float, default=5.0,
                   help="incertitude (m) sur la position par rapport au modèle de référence")
    p.add_argument("--horizon-weight", type=float, default=1.0)
    p.add_argument("--gsd", type=float, default=None)
    p.add_argument("--plane-z", type=float, default=0.0)
    p.set_defaults(func=cmd_track)

    p = sub.add_parser("joint", help="calibration jointe multi-images (internes partagés)")
    p.add_argument("--site", action="append", nargs="+", metavar="ARG",
                   help="CAM COUCHE PAIRS [LAT LON] — répéter pour chaque image")
    p.add_argument("--pairs", action="append", nargs="+", metavar="PAIRS.json",
                   help="fichiers de paires (glob accepté) ; image caméra et couche de référence sont lues "
                        "dans leurs métadonnées (écrites par 'track')")
    p.add_argument("--layer", "--sat", dest="layer", default=None,
                   help="couche de référence imposée pour tous les --pairs")
    p.add_argument("--cam-of", default=None, metavar="DOSSIER_OU_MOTIF",
                   help="où trouver l'image d'un --pairs : un dossier (nom déduit du fichier de "
                        "paires) ou un motif, ex. 'selection/{stem}.jpg'")
    p.add_argument("--gsd", type=float, default=None)
    p.add_argument("--plane-z", type=float, default=0.0)
    p.add_argument("--out", required=True, help="JSON des internes partagés")
    p.add_argument("--free-intr", default="f,k1", help="internes partagés par TOUTES les images")
    p.add_argument("--free-group", default="",
                   help="paramètres communs aux images d'une même caméra, ex. Xc,Yc,Zc "
                        "(vide = chaque image a sa pose complète)")
    p.add_argument("--free-pose", default=None,
                   help="paramètres propres à chaque image (défaut : yaw,pitch,roll si "
                        "--free-group, sinon la pose complète)")
    p.add_argument("--group", action="append", default=None,
                   help="nom de caméra d'un --site (répéter, même ordre). Par défaut : l'image de "
                        "référence enregistrée par 'track' dans le fichier de paires")
    p.add_argument("--moves", default=None, metavar="CSV",
                   help="CSV aoi,yyyymmdd,hhmm des mouvements de caméra : ajoute valid_from / "
                        "valid_to (fenêtre de validité) à chaque image")
    p.add_argument("--out-dir", default=None, help="dossier des fichiers camX_joint.json")
    p.add_argument("--verbose", action="store_true", help="rapport détaillé par image")
    p.add_argument("--prior-h", default=None, help="hauteur a priori 'h' ou 'h,sigma' (tous les sites)")
    p.add_argument("--prior-sigma", type=float, default=100.0)
    p.add_argument("--prior-px", type=float, default=20.0)
    p.add_argument("--horizon-weight", type=float, default=1.0)
    p.add_argument("--bound", action="append", default=None, metavar="NOM,MIN,MAX")
    p.add_argument("--f-scale", type=float, default=5.0)
    p.add_argument("--cross", action="store_true", help="validation croisée par site")
    p.add_argument("--fig", default="joint_residus.png",
                   help="figures sauvées : prefix.png -> prefix_site0.png, ... ('' pour désactiver)")
    p.add_argument("--grid", type=float, default=None, help="pas de la grille sol (m)")
    p.add_argument("--grid-align", choices=["cam", "north"], default="cam")
    p.set_defaults(func=cmd_joint)

    p = sub.add_parser("fetch", help="télécharger une couche de référence (BD ORTHO de l'IGN par défaut)")
    p.add_argument("--out", default=None, help="GeoTIFF à écrire")
    p.add_argument("--zone", default=None, metavar="POLYGONE",
                   help="prendre l'emprise d'un polygone (GeoJSON) ; ajoutez --margin pour voir autour")
    p.add_argument("--like", default=None, metavar="RASTER",
                   help="prendre la même emprise qu'un raster géoréférencé existant")
    p.add_argument("--bbox", default=None, metavar="LON_MIN,LAT_MIN,LON_MAX,LAT_MAX", help="emprise en degrés WGS84")
    p.add_argument("--center", default=None, metavar="LAT,LON", help="centre de la zone en degrés WGS84")
    p.add_argument("--size", default="2000", metavar="L[,H]",
                   help="avec --center : largeur[,hauteur] de la zone en mètres (défaut 2000)")
    p.add_argument("--margin", type=float, default=0.0, help="marge ajoutée autour de la zone (m)")
    p.add_argument("--res", type=float, default=0.2, help="résolution demandée en m/pixel (défaut 0.2)")
    p.add_argument("--url", default="https://data.geopf.fr/wms-r", help="adresse du service WMS")
    p.add_argument("--wms-layer", default="ORTHOIMAGERY.ORTHOPHOTOS",
                   help="nom de la couche du service (voir --list) ; défaut : les photographies "
                        "aériennes les plus récentes de l'IGN, jusqu'à 20 cm")
    p.add_argument("--all", nargs="?", const="photos", default=None, metavar="SELECTION",
                   help="télécharger toutes les couches d'une sélection qui montrent quelque chose sur la "
                        "zone, dans --out-dir. SELECTION : photos, irc, pleiades, spot, lidar et/ou des "
                        "fragments de nom, séparés par des virgules (défaut : photos)")
    p.add_argument("--out-dir", default=None, help="dossier de sortie pour --all")
    p.add_argument("--preview-only", action="store_true",
                   help="avec --all : ne produire que les aperçus et la planche-contact, sans télécharger")
    p.add_argument("--overwrite", action="store_true", help="avec --all : refaire les fichiers déjà présents")
    p.add_argument("--native", action="store_true",
                   help="demander chaque couche sur sa grille d'origine, sans rééchantillonnage : le plus "
                        "précis (le fichier est alors dans la projection de la couche, pas en UTM)")
    p.add_argument("--native-max", type=float, default=None, metavar="METRES",
                   help="avec --all : ne garder que les images dont la résolution native est au moins aussi "
                        "fine, ex. 0.25 pour le 20 cm seulement (les altitudes ne sont pas concernées)")
    p.add_argument("--crs", default=None, help="CRS projeté de sortie, ex. EPSG:2154 (défaut : zone UTM locale)")
    p.add_argument("--format", default="image/geotiff",
                   help="format demandé au service : image/geotiff (sans perte) ou image/jpeg (plus léger)")
    p.add_argument("--list", nargs="?", const="", default=None, metavar="MOTIF",
                   help="lister les couches du service dont le nom contient MOTIF, sans rien télécharger")
    p.set_defaults(func=cmd_fetch)

    p = sub.add_parser("relayer", help="convertir des fichiers de paires vers une autre couche de référence")
    p.add_argument("--pairs", nargs="+", required=True)
    p.add_argument("--from", required=True, metavar="COUCHE", help="couche sur laquelle les paires ont été pointées")
    p.add_argument("--to", required=True, metavar="COUCHE", help="nouvelle couche")
    p.add_argument("--out", default=None, help="fichier de sortie (un seul fichier de paires)")
    p.add_argument("--out-dir", default=None, help="dossier de sortie (mêmes noms de fichiers)")
    p.set_defaults(func=cmd_relayer)

    p = sub.add_parser("map", help="convertir des pixels caméra en coordonnées sol")
    common(p, cam=False)
    p.add_argument("--model", default=None)
    p.add_argument("--uv", nargs="+", required=True, help="u,v [u,v ...]")
    p.set_defaults(func=cmd_map)

    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()