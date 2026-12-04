"""Ligne de commande.

  python -m cam2world pick   --cam cam1.jpg --sat sat.tif [--gsd 0.5] --pairs cam1_pairs.json [--model cam1.json]
  python -m cam2world calib  --cam cam1.jpg --sat sat.tif --pairs cam1_pairs.json --out cam1.json
                           [--init legacy.json | --f0 6500] [--free f,Xc,Yc,Zc,yaw,pitch,roll,k1,k2]
                           [--loo] [--compare-dist] [--plane-z 0]
  python -m cam2world viz    --cam cam1.jpg --sat sat.tif --pairs cam1_pairs.json --model cam1.json [--out fig.png]
  python -m cam2world ortho  --cam cam1.jpg --sat sat.tif --model cam1.json --out ortho.png [--max-dist 800]
  python -m cam2world map    --sat sat.tif --model cam1.json --uv 1234,2345 3456,4321   (pixels -> sol / lat-lon)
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
from .sat import SatImage
from . import calib, gui, track as trk, timewin as tw


def save_model(model, path, sat, extra=None):
    """Sauve le modèle en ajoutant les coordonnées géographiques de la caméra (lisibles,
    et directement utilisables dans QGIS)."""
    d = model.to_dict()
    d.update(extra or {})
    if sat.georeferenced:
        lat, lon = sat.ground_to_latlon(model.Xc, model.Yc)
        d["lat"] = round(lat, 8)
        d["lon"] = round(lon, 8)
        d["crs_xy"] = str(sat.metric_crs)          # CRS de Xc, Yc (mètres)
        d["crs_xy_epsg"] = sat.metric_crs.to_epsg()
    d["_note"] = ("Xc, Yc en mètres dans crs_xy ; lat/lon en degrés WGS84 (EPSG:4326). "
                  "yaw = cap de l'axe optique en degrés, horaire depuis le nord ; "
                  "pitch < 0 = vers le bas ; Zc = hauteur au-dessus du plan de référence.")
    with open(path, "w") as fh:
        json.dump(d, fh, indent=2, ensure_ascii=False)
    return d


def save_geojson(path, models, sat, names=None, z_plane=0.0, fov_m=None):
    """GeoJSON WGS84 pour QGIS : un point par caméra (avec ses paramètres en attributs)
    et l'emprise au sol de chaque image en polygone."""
    if not sat.georeferenced:
        print("[geojson] image satellite non géoréférencée : pas de sortie GeoJSON")
        return
    names = names or [f"site {i}" for i in range(len(models))]
    feats = []
    for m, name in zip(models, names):
        lat, lon = sat.ground_to_latlon(m.Xc, m.Yc)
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
            ring = [list(sat.ground_to_latlon(x, y))[::-1] for x, y in P[ok, :2]]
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


def _load_sat(args):
    return SatImage(args.sat, gsd=args.gsd)


def legacy_to_model(legacy_path, sat, w, h, cam_px=None):
    """Convertit ton fichier {intrinsics, extrinsics, georeference} en CameraModel.
    La position vient de lat/lon (GeoTIFF requis) ou de --cam-px col,row sur le satellite."""
    with open(legacy_path) as fh:
        d = json.load(fh)["parameters"]
    intr, ext, geo = d["intrinsics"], d["extrinsics"], d["georeference"]
    dc = intr.get("dist_coeffs", {})
    if cam_px is not None:
        X, Y = sat.pixel_to_ground(cam_px)[0]
    elif sat.georeferenced and "lat" in geo:
        X, Y = sat.latlon_to_ground(geo["lat"], geo["lon"])
    else:
        sys.exit("Position caméra : image sat non géoréférencée, donnez --cam-px col,row")
    f = 0.5 * (intr.get("fx", w) + intr.get("fy", w))
    m = CameraModel(w=w, h=h, f=f, Xc=X, Yc=Y, Zc=ext["camera_height"],
                    yaw=ext.get("yaw_deg", 0.0) + geo.get("north_offset_deg", 0.0),
                    pitch=ext["pitch_deg"], roll=ext.get("roll_deg", 0.0),
                    k1=dc.get("k1", 0), k2=dc.get("k2", 0), k3=dc.get("k3", 0),
                    p1=dc.get("p1", 0), p2=dc.get("p2", 0))
    return m


def cmd_pick(args):
    cam = _load_cam(args.cam)
    sat = _load_sat(args)
    pairs, horizon, meta_pick = None, None, None
    if args.pairs and os.path.exists(args.pairs):
        uv, sp, meta_pick = gui.load_pairs(args.pairs)
        pairs, horizon = (uv, sp), meta_pick["horizon"]
        print(f"[pick] {len(uv)} paires et {len(horizon)} points d'horizon existants chargés")
    model = CameraModel.load(args.model) if args.model else None
    kw = dict(pairs=pairs, model=model, z_plane=args.plane_z, horizon=horizon, meta=meta_pick)
    if args.ui == "tk":
        from .gui_tk import TkPairPicker
        TkPairPicker(cam, sat, args.pairs, **kw)
    else:
        gui.PairPicker(cam, sat, args.pairs, **kw)


def cmd_calib(args):
    cam = _load_cam(args.cam)
    h, w = cam.shape[:2]
    sat = _load_sat(args)
    uv, sat_px, meta = gui.load_pairs(args.pairs)
    horizon = meta["horizon"] if args.horizon_weight > 0 else np.zeros((0, 2))
    ground = sat.pixel_to_ground(sat_px)
    free = args.free.split(",")
    print(f"[calib] {len(uv)} paires, {len(horizon)} points d'horizon (poids {args.horizon_weight}), "
          f"paramètres libres : {free}, GSD sat = {sat.gsd():.2f} m/px")

    init = None
    if args.init:
        cam_px = tuple(map(float, args.cam_px.split(","))) if args.cam_px else None
        init = legacy_to_model(args.init, sat, w, h, cam_px)
        print("[calib] init depuis fichier :", init)
    elif args.model_init:
        init = CameraModel.load(args.model_init)

    # --- a priori : c'est ici que sert ton "±10 m" ---
    priors = {}
    if args.prior_pos:
        pos = list(map(float, args.prior_pos.split(",")))
        if len(pos) == 2 and args.cam_px is None:
            X, Y = sat.pixel_to_ground(pos)[0]  # donné en pixels sat
        elif len(pos) == 2:
            X, Y = sat.latlon_to_ground(pos[0], pos[1])
        else:
            X, Y = pos[0], pos[1]
        priors["Xc"] = (X, args.prior_sigma); priors["Yc"] = (Y, args.prior_sigma)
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
    if sat.georeferenced:
        lat, lon = sat.ground_to_latlon(model.Xc, model.Yc)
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

    save_model(model, args.out, sat)
    print(f"\n[calib] modèle sauvé : {args.out}")
    if sat.georeferenced:
        save_geojson(os.path.splitext(args.out)[0] + ".geojson", [model], sat,
                     [os.path.basename(args.cam)], args.plane_z)
    if args.fig:
        gui.plot_residuals(cam, sat, model, uv, sat_px, inl, args.plane_z, out=args.fig, show=False,
                           grid_step_m=args.grid, horizon=horizon, grid_align=args.grid_align)


def cmd_viz(args):
    cam = _load_cam(args.cam)
    sat = _load_sat(args)
    model = CameraModel.load(args.model)
    uv, sat_px, meta = gui.load_pairs(args.pairs)
    ground = sat.pixel_to_ground(sat_px)
    inl = calib.robust_inliers(model, ground, uv, args.plane_z)
    gui.plot_residuals(cam, sat, model, uv, sat_px, inl, args.plane_z, out=args.out,
                       show=not args.no_show, max_dist=args.max_dist, grid_step_m=args.grid,
                       horizon=meta["horizon"], grid_align=args.grid_align)


def cmd_ortho(args):
    cam = _load_cam(args.cam)
    sat = _load_sat(args)
    model = CameraModel.load(args.model)
    roi = tuple(map(int, args.roi.split(","))) if args.roi else None
    ortho, mask, overlay = gui.ortho_warp(cam, model, sat, args.plane_z, args.max_dist, roi, args.alpha)
    cv2.imwrite(args.out, overlay)
    base = args.out.rsplit(".", 1)
    cv2.imwrite(f"{base[0]}_ortho_only.{base[1]}", ortho)
    print(f"[ortho] {args.out} (superposition) et {base[0]}_ortho_only.{base[1]} écrits ; "
          f"{mask.mean() * 100:.1f}% du sat couvert")


def cmd_track(args):
    """Transporte les paires d'une image de référence vers d'autres images de la même zone."""
    ref = _load_cam(args.ref)
    uv0, sat_px, meta = gui.load_pairs(args.ref_pairs)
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
            M, inl, nm = trk.estimate_image_transform(ref, img, kind=args.mode,
                                                      ransac_px=args.ransac_px)
        except RuntimeError as e:
            print(f"[track] {path} : {e} — points recopiés sans transformation")
            M, inl, nm = np.eye(3), 0, 0
        uv = trk.apply_transform(M, uv0)
        hz = trk.apply_transform(M, hz0) if len(hz0) else hz0
        inside = (uv[:, 0] >= 0) & (uv[:, 0] < img.shape[1]) & (uv[:, 1] >= 0) & (uv[:, 1] < img.shape[0])
        if not inside.all():
            print(f"[track] {path} : {(~inside).sum()} point(s) sortis de l'image, conservés quand même")
        gui.save_pairs(out, uv, sat_px, {"sat_image": meta.get("sat_image"), "from_pairs": args.ref_pairs,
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

    # --sat facultatif : le chemin du satellite est déjà dans le fichier de paires
    sat_path = args.sat or meta.get("sat_image")
    if not sat_path or not os.path.exists(sat_path):
        sys.exit(f"image satellite introuvable ({sat_path!r}). Précisez --sat chemin/sat.tif")
    sat = SatImage(sat_path, gsd=args.gsd)
    ref_model = CameraModel.load(args.model) if args.model else None

    free = args.free.split(",")
    inter = [n for n in free if n in calib.INTR_NAMES]
    if inter and ref_model is not None:
        sys.exit(f"--free contient des paramètres internes ({inter}) : interdit dans track, "
                 f"les internes viennent de --model et restent figés.")

    def make_refit(ref):
        """Recalibrage pose seule (internes figés) utilisé par l'interface et au démarrage."""
        intr = {n: getattr(ref, n) for n in calib.INTR_NAMES}

        def _refit(uv, sat_px, horizon):
            ground = sat.pixel_to_ground(sat_px)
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
            TkPairPicker(_load_cam(path), sat, out, pairs=(uv, sp), horizon=m2["horizon"],
                         model=model_i, z_plane=args.plane_z, refit=refit, meta=m2)

    # --- calibration image par image : SEULE la pose bouge, les internes sont figés ---
    if ref_model is None:
        print("\n[track] pas de --model : aucune calibration lancée (seuls les fichiers de paires "
              "sont écrits). Donnez --model cam2.json pour calibrer chaque image.")
        return
    intr = {n: getattr(ref_model, n) for n in calib.INTR_NAMES}   # f, cx, cy, k1..k3, p1, p2
    print(f"\n[track] calibration par image — internes figés : " +
          ", ".join(f"{k}={v:.5g}" for k, v in intr.items() if v) + f" ; libres : {free}")
    print(f"{'image':>26} {'n':>3} {'med px':>7} {'med m':>6} {'Δyaw':>7} {'Δpitch':>7} {'Δroll':>7} "
          f"{'Δpos m':>7} {'Δh m':>6}")
    models, results = [], []
    for path, out in outs:
        uv, sp, m2 = gui.load_pairs(out)
        ground = sat.pixel_to_ground(sp)
        m, _ = refit(uv, sp, m2["horizon"])
        inl = calib.robust_inliers(m, ground, uv, args.plane_z)
        e_px, e_m, _ = calib.errors(m, ground, uv, args.plane_z)
        os.makedirs(args.out_dir or os.path.dirname(out) or ".", exist_ok=True)
        mjson = os.path.join(args.out_dir or os.path.dirname(out) or ".",
                             os.path.splitext(os.path.basename(path))[0] + ".json")
        save_model(m, mjson, sat, extra=dict(source_image=path, pairs=out,
                                             intrinsics_from=args.model))
        d = np.hypot(m.Xc - ref_model.Xc, m.Yc - ref_model.Yc)
        def dang(a, b):
            return (a - b + 180) % 360 - 180
        print(f"{os.path.basename(path):>26} {inl.sum():>3} {np.median(e_px[inl]):>7.1f} "
              f"{np.median(e_m[inl]):>6.2f} {dang(m.yaw, ref_model.yaw):>+7.3f} "
              f"{dang(m.pitch, ref_model.pitch):>+7.3f} {dang(m.roll, ref_model.roll):>+7.3f} "
              f"{d:>7.2f} {m.Zc - ref_model.Zc:>+6.2f}")
        models.append(m); results.append((path, mjson))
    if sat.georeferenced:
        gj = os.path.join(args.out_dir or ".", "track_cameras.geojson")
        save_geojson(gj, models, sat, [os.path.basename(p) for p, _ in results], args.plane_z)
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
    sites, cams, sats, uvs, spxs, outs, gnames = [], [], [], [], [], [], []
    w = h = None

    # --- liste unifiée des images à traiter ---
    specs = []
    for spec in (args.site or []):
        if len(spec) not in (3, 5):
            sys.exit("--site CAM SAT PAIRS [LAT LON]")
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
            satpath = args.sat or md.get("sat_image")
            if not campath or not os.path.exists(campath):
                sys.exit(f"{pj} : image caméra introuvable ({campath!r}). Ce fichier de paires "
                         f"ne mémorise pas son image ; ajoutez --cam-of DOSSIER (les images y sont "
                         f"cherchées sous le nom '{stem}.*') ou --cam-of 'dossier/{{stem}}.jpg'.")
            if not satpath or not os.path.exists(satpath):
                sys.exit(f"{pj} : image satellite introuvable ({satpath!r}). Précisez --sat.")
            specs.append([campath, satpath, pj])
    if not specs:
        sys.exit("Aucune image : donnez --site ou --pairs.")
    args.site = specs                        # le reste du code travaille sur cette liste

    for spec in specs:
        cam = _load_cam(spec[0])
        if w is None:
            h, w = cam.shape[:2]
        elif cam.shape[:2] != (h, w):
            sys.exit(f"{spec[0]} : taille {cam.shape[1]}x{cam.shape[0]} != {w}x{h} — pas la même caméra ?")
        sat = SatImage(spec[1], gsd=args.gsd)
        uv, sat_px, meta = gui.load_pairs(spec[2])
        ground = sat.pixel_to_ground(sat_px)
        priors = {}
        if len(spec) == 5:
            X, Y = sat.latlon_to_ground(float(spec[3]), float(spec[4]))
            priors["Xc"] = (X, args.prior_sigma); priors["Yc"] = (Y, args.prior_sigma)
        if args.prior_h:
            hv, hs = (args.prior_h.split(",") + [str(args.prior_sigma)])[:2]
            priors["Zc"] = (float(hv), float(hs))
        sites.append(dict(ground=ground, uv=uv, horizon=meta["horizon"] if args.horizon_weight > 0 else None,
                          horizon_w=args.horizon_weight, priors=priors, z_plane=args.plane_z))
        cams.append(cam); sats.append(sat); uvs.append(uv); spxs.append(sat_px)
        outs.append(os.path.splitext(spec[2])[0].replace("_pairs", "") + "_joint.json")
        # groupe = caméra : image de référence du transport, sinon dossier du fichier de paires,
        # sinon l'image elle-même
        gnames.append(meta.get("from_image") or meta.get("from_pairs")
                      or os.path.basename(os.path.dirname(os.path.abspath(spec[2]))) or spec[0])
        print(f"[joint] image {len(sites)-1} : {spec[0]}  {len(uv)} paires, {len(meta['horizon'])} pts horizon, "
              f"GSD {sat.gsd():.2f}")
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
            if sats[groups.index(k)].georeferenced:
                lat, lon = sats[groups.index(k)].ground_to_latlon(m.Xc, m.Yc)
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
        save_model(m, outs[i], sats[i])
    if sats[0].georeferenced and len(set(sat.path for sat in sats)) == 1:
        save_geojson(os.path.splitext(args.out)[0] + "_cameras.geojson", models, sats[0],
                     [os.path.basename(spec[0]) for spec in args.site], args.plane_z)
    elif sats[0].georeferenced:
        for i, (m, sat_i, spec) in enumerate(zip(models, sats, args.site)):
            save_geojson(os.path.splitext(outs[i])[0] + ".geojson", [m], sat_i,
                         [os.path.basename(spec[0])], args.plane_z)
    # --- un fichier par caméra : internes + position + toutes les images avec leur fenêtre ---
    moves = tw.read_moves(args.moves) if args.moves else {}
    if args.moves:
        print(f"\n[joint] mouvements lus : " +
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
        m0k, satk = models[idx[0]], sats[idx[0]]
        doc = dict(camera=aoi, n_images=len(idx), plane_z=args.plane_z,
                   intrinsics={n: getattr(m0k, n) for n in ["w", "h"] + list(calib.INTR_NAMES)},
                   position=dict(Xc=m0k.Xc, Yc=m0k.Yc, Zc=m0k.Zc),
                   shared=dict(intrinsics=free_intr, per_camera=free_group, per_image=free_pose),
                   images=[])
        if satk.georeferenced:
            lat, lon = satk.ground_to_latlon(m0k.Xc, m0k.Yc)
            doc["position"].update(lat=round(lat, 8), lon=round(lon, 8),
                                   crs_xy=str(satk.metric_crs), crs_xy_epsg=satk.metric_crs.to_epsg())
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

    # figures : une par site + une vue groupée si les sites partagent l'image satellite
    if args.fig:
        import matplotlib.pyplot as plt
        base, ext = os.path.splitext(args.fig)
        ext = ext or ".png"
        for i, (m, s) in enumerate(zip(models, sites)):
            fig = gui.plot_residuals(cams[i], sats[i], m, uvs[i], spxs[i], s["inl"], args.plane_z,
                                     out=f"{base}_site{i}{ext}", show=False,
                                     horizon=s.get("horizon"), grid_step_m=args.grid,
                                     grid_align=args.grid_align)
            plt.close(fig)
        if len(set(sat.path for sat in sats)) == 1:
            names = [os.path.basename(spec[0]) for spec in args.site]
            fig = gui.plot_overview(sats[0], models, uvs, spxs, [s["inl"] for s in sites],
                                    args.plane_z, out=f"{base}_groupe{ext}", labels=names)
            plt.close(fig)
        else:
            print("[joint] vue groupée ignorée : les sites n'utilisent pas la même image satellite")
    if args.cross and len(sites) >= 3:
        print("\n=== VALIDATION CROISÉE PAR SITE (internes appris sur les autres) ===")
        cv = calib.cross_validate_sites(sites, w, h, **kw)
        for i, (e_px, e_m, intr_i) in enumerate(cv):
            print(f"  site {i} : médiane {e_px:6.1f} px  {e_m:5.2f} m   internes sans lui : " +
                  ", ".join(f"{n}={v:.4g}" for n, v in intr_i.items()))
        print("  -> si ces erreurs sont proches de celles de l'ajustement joint, les internes généralisent.")


def cmd_map(args):
    sat = _load_sat(args)
    model = CameraModel.load(args.model)
    uv = np.array([list(map(float, s.split(","))) for s in args.uv])
    P, ok = model.image_to_ground(uv, args.plane_z)
    px = sat.ground_to_pixel(P[:, :2])
    for i in range(len(uv)):
        if not ok[i]:
            print(f"{uv[i]} -> au-dessus de l'horizon / hors plan")
            continue
        s = f"cam {uv[i]} -> sol X={P[i,0]:.2f} Y={P[i,1]:.2f}  sat px=({px[i,0]:.1f}, {px[i,1]:.1f})"
        if sat.georeferenced:
            lat, lon = sat.ground_to_latlon(P[i, 0], P[i, 1])
            s += f"  lat={lat:.6f} lon={lon:.6f}"
        print(s)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="cam2world", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, cam=True):
        if cam:
            p.add_argument("--cam", required=True, help="image caméra")
        p.add_argument("--sat", required=True, help="image satellite (GeoTIFF de préférence)")
        p.add_argument("--gsd", type=float, default=None, help="m/pixel si le sat n'est pas géoréférencé")
        p.add_argument("--plane-z", type=float, default=0.0,
                       help="altitude du plan de référence (marée) dans le repère sol, m")

    p = sub.add_parser("pick", help="pointer les paires (interface)")
    common(p)
    p.add_argument("--pairs", required=True, help="fichier JSON de paires (créé/complété)")
    p.add_argument("--model", default=None, help="modèle existant pour afficher la prédiction")
    p.add_argument("--ui", choices=["tk", "mpl"], default="tk", help="interface : tkinter (défaut) ou matplotlib")
    p.set_defaults(func=cmd_pick)

    p = sub.add_parser("calib", help="estimer le modèle")
    common(p)
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True, help="modèle JSON de sortie")
    p.add_argument("--init", default=None, help="ton fichier legacy {intrinsics,extrinsics,georeference}")
    p.add_argument("--model-init", default=None, help="modèle cam2world existant comme init")
    p.add_argument("--cam-px", default=None, help="col,row de la caméra sur le sat (si pas de GeoTIFF)")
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
    p.add_argument("--prior-pos", default=None,
                   help="position a priori de la caméra : 'col,row' (pixels sat), 'X,Y' (m, avec "
                        "--cam-px pour lever l'ambiguïté... ) ou 'lat,lon' si GeoTIFF")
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
    p.add_argument("--pairs", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", default=None)
    p.add_argument("--max-dist", type=float, default=None)
    p.add_argument("--grid", type=float, default=None, help="pas de la grille sol (m)")
    p.add_argument("--grid-align", choices=["cam", "north"], default="cam")
    p.add_argument("--no-show", action="store_true")
    p.set_defaults(func=cmd_viz)

    p = sub.add_parser("ortho", help="projeter la photo sur le satellite")
    common(p)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-dist", type=float, default=None, help="distance max au sol (m)")
    p.add_argument("--roi", default=None, help="col0,row0,col1,row1 en pixels sat")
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
    p.add_argument("--sat", default=None,
                   help="image satellite pour --edit (par défaut : celle du fichier de paires)")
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
                   help="CAM SAT PAIRS [LAT LON] — répéter pour chaque image")
    p.add_argument("--pairs", action="append", nargs="+", metavar="PAIRS.json",
                   help="fichiers de paires (glob accepté) ; image caméra et satellite sont lus "
                        "dans leurs métadonnées (écrites par 'track')")
    p.add_argument("--sat", default=None, help="satellite imposé pour tous les --pairs")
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

    p = sub.add_parser("map", help="convertir des pixels caméra en coordonnées sol")
    common(p, cam=False)
    p.add_argument("--model", required=True)
    p.add_argument("--uv", nargs="+", required=True, help="u,v [u,v ...]")
    p.set_defaults(func=cmd_map)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()