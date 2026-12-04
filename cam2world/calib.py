"""Estimation du modèle caméra à partir de paires (pixel caméra <-> point sol).

Pipeline :
  1. Homographie sol->image par DLT + RANSAC (cv2.findHomography) : rejet des mauvaises paires.
  2. Décomposition de l'homographie en (f, R, C) sous les hypothèses fx = fy, point
     principal au centre. Multi-départ sur la focale (mal identifiable depuis un plan).
  3. Raffinement Levenberg-Marquardt robuste (scipy least_squares, perte soft_l1) avec :
       - bornes physiques (focale, hauteur, distorsion) pour interdire les solutions dégénérées,
       - a priori optionnels (position ±sigma, hauteur, focale) : c'est là que sert ton ±10 m.
  4. Validation leave-one-out : erreur en pixels image et en mètres au sol.

`ground` est (N,2) [X,Y] dans le repère sol ; tous les points sont sur le plan Z = z_plane.
"""
from __future__ import annotations

import numpy as np
import cv2
from scipy.optimize import least_squares

from .model import CameraModel, R_to_ypr

DEFAULT_FREE = ["f", "Xc", "Yc", "Zc", "yaw", "pitch", "roll", "k1"]
DIST_NAMES = ("k1", "k2", "k3", "p1", "p2")


def ground3(ground, z_plane=0.0):
    """(N,2) [X,Y] -> (N,3) [X,Y,z_plane]."""
    g = np.asarray(ground, float).reshape(-1, 2)
    return np.column_stack([g, np.full(len(g), z_plane)])


def default_bounds(w, h):
    inf = np.inf
    return {"f": (0.2 * w, 8.0 * w), "cx": (0.0, w), "cy": (0.0, h),
            "Xc": (-inf, inf), "Yc": (-inf, inf), "Zc": (0.5, 1000.0),
            "yaw": (-720.0, 720.0), "pitch": (-89.0, 89.0), "roll": (-90.0, 90.0),
            "k1": (-2.0, 2.0), "k2": (-2.0, 2.0), "k3": (-2.0, 2.0),
            "p1": (-0.2, 0.2), "p2": (-0.2, 0.2)}


# ----------------------------------------------------------------------------
# 1. homographie robuste
# ----------------------------------------------------------------------------
def estimate_homography(ground, uv, ransac_px=50.0):
    """H tel que uv ~ H @ [X, Y, 1]. Retourne H et le masque d'inliers."""
    g = np.ascontiguousarray(np.asarray(ground, np.float64).reshape(-1, 2)).reshape(-1, 1, 2)
    u = np.asarray(uv, np.float64).reshape(-1, 1, 2)
    if len(g) < 4:
        raise ValueError("Il faut au moins 4 paires.")
    H, mask = cv2.findHomography(g, u, cv2.RANSAC, ransac_px)
    if H is None:
        raise RuntimeError("Echec de findHomography.")
    return H, mask.ravel().astype(bool)


# ----------------------------------------------------------------------------
# 2. décomposition
# ----------------------------------------------------------------------------
def focal_from_homography(H, cx, cy):
    """Focale (fx = fy) à partir d'une seule homographie plan->image (contraintes de Zhang).
    Souvent mal conditionné : sert de candidat parmi d'autres dans le multi-départ."""
    T = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.]])
    Hn = T @ H
    h1, h2 = Hn[:, 0], Hn[:, 1]
    A = np.array([[h1[0] * h2[0] + h1[1] * h2[1]],
                  [h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2]])
    b = -np.array([h1[2] * h2[2], h1[2] ** 2 - h2[2] ** 2])
    a, *_ = np.linalg.lstsq(A, b, rcond=None)
    a = float(a[0])
    return None if a <= 0 else 1.0 / np.sqrt(a)


def pose_from_homography(H, K, ground, z_plane=0.0):
    """(R_c2w, C) à partir de H = K [r1 r2 t] (à un facteur près)."""
    M = np.linalg.inv(K) @ H
    lam = 0.5 * (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    M = M / lam
    g = np.asarray(ground, float).reshape(-1, 2)
    P = np.column_stack([g, np.zeros(len(g))])
    best = None
    for sign in (1, -1):
        Ms = sign * M
        r1, r2, t = Ms[:, 0], Ms[:, 1], Ms[:, 2]
        R = np.column_stack([r1, r2, np.cross(r1, r2)])
        U, _, Vt = np.linalg.svd(R)
        R = U @ Vt
        if np.linalg.det(R) < 0:
            R = -R
        depth = (R @ P.T + t[:, None])[2]
        C = -R.T @ t
        score = np.mean(depth > 0) + (1.0 if C[2] > 0 else 0.0)
        if best is None or score > best[0]:
            best = (score, R, C)
    _, R_w2c, C = best
    C = C.copy()
    C[2] += z_plane
    return R_w2c.T, C


def init_from_homography(H, inl, ground, w, h, f, z_plane=0.0):
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.]])
    R_c2w, C = pose_from_homography(H, K, np.asarray(ground, float).reshape(-1, 2)[inl], z_plane)
    yaw, pitch, roll = R_to_ypr(R_c2w)
    return CameraModel(w=w, h=h, f=f, Xc=C[0], Yc=C[1], Zc=C[2], yaw=yaw, pitch=pitch, roll=roll)


# ----------------------------------------------------------------------------
# 3. raffinement
# ----------------------------------------------------------------------------
def residuals_px(model, ground, uv, z_plane=0.0):
    pred, ok = model.project(ground3(ground, z_plane))
    r = pred - np.asarray(uv, float).reshape(-1, 2)
    r[~ok] = 1e4  # points derrière la caméra : pénalité forte
    return r


def refine(model, ground, uv, free=DEFAULT_FREE, z_plane=0.0, loss="soft_l1", f_scale=5.0,
           weights=None, priors=None, prior_px=20.0, bounds=None, horizon=None, horizon_w=1.0,
           fixed=None, verbose=0):
    """Levenberg-Marquardt robuste borné sur les paramètres `free`.
    fixed   : {nom: valeur} imposés (retirés de `free`).
    priors  : {nom: (valeur, sigma)} ; un écart d'un sigma coûte `prior_px` pixels.
    bounds  : {nom: (lo, hi)} ; défaut = default_bounds(w, h).
    horizon : pixels (M,2) pointés sur la ligne d'horizon marin ; résidu = élévation du rayon
              en pixels, pondéré par horizon_w."""
    G = np.asarray(ground, float).reshape(-1, 2)
    uv = np.asarray(uv, float).reshape(-1, 2)
    wts = np.ones(len(uv)) if weights is None else np.asarray(weights, float)
    if fixed:
        model = model.with_vector(list(fixed.keys()), list(fixed.values()))
        free = [n for n in free if n not in fixed]
    priors = {k: v for k, v in (priors or {}).items() if k in free}
    b = default_bounds(model.w, model.h)
    b.update(bounds or {})
    lo = np.array([b[n][0] for n in free]); hi = np.array([b[n][1] for n in free])
    x0 = np.clip(model.get_vector(free), lo + 1e-9, hi - 1e-9)

    hz = None if horizon is None or len(horizon) == 0 else np.asarray(horizon, float).reshape(-1, 2)

    def fun(x):
        m = model.with_vector(free, x)
        r = (residuals_px(m, G, uv, z_plane) * wts[:, None]).ravel()
        if hz is not None:
            r = np.concatenate([r, horizon_w * m.horizon_residual_px(hz)])
        if priors:
            pr = [(x[free.index(n)] - mu) / sig * prior_px for n, (mu, sig) in priors.items()]
            r = np.concatenate([r, pr])
        return r

    res = least_squares(fun, x0, method="trf", loss=loss, f_scale=f_scale, bounds=(lo, hi),
                        x_scale="jac", max_nfev=3000, verbose=max(verbose, 0))
    out = model.with_vector(free, res.x)
    out_at_bound = [n for n, v, l, u in zip(free, res.x, lo, hi)
                    if np.isfinite(l) and (abs(v - l) < 1e-6 * max(1, abs(l)) or abs(v - u) < 1e-6 * max(1, abs(u)))]
    res.at_bound = out_at_bound
    return out, res


def _robust_cost(model, ground, uv, z_plane):
    e = np.linalg.norm(residuals_px(model, ground, uv, z_plane), axis=1)
    return float(np.median(e))


def fit(ground, uv, w, h, free=DEFAULT_FREE, init=None, f0=None, z_plane=0.0, ransac_px=50.0,
        f_scale=5.0, priors=None, prior_px=20.0, bounds=None, horizon=None, horizon_w=1.0,
        fixed=None, verbose=0):
    """Pipeline complet : init (fourni, ou multi-départ par homographie) -> raffinement.
    Retourne (modèle, inliers, résultat scipy)."""
    G = np.asarray(ground, float).reshape(-1, 2)
    uv = np.asarray(uv, float).reshape(-1, 2)
    H, inl = estimate_homography(G, uv, ransac_px)
    if inl.sum() < 6:
        print(f"[fit] attention : seulement {inl.sum()} inliers RANSAC")
    free_nodist = [n for n in free if n not in DIST_NAMES]

    # --- candidats d'initialisation (dans un repère local centré : les coordonnées UTM
    #     de l'ordre de 1e6 m rendent la décomposition de l'homographie instable) ---
    G0 = G[inl].mean(axis=0)
    Gc = G - G0
    H, _ = estimate_homography(Gc[inl], uv[inl], ransac_px)
    candidates = []
    if init is not None:
        candidates.append(("init fourni", init))
    fs = []
    if f0 is not None:
        fs.append(f0)
    if priors and "f" in priors:
        fs.append(priors["f"][0])
    fh = focal_from_homography(H, (w - 1) / 2, (h - 1) / 2)
    if fh is not None and 0.2 * w < fh < 8 * w:
        fs.append(fh)
    fs += [0.6 * w, 1.0 * w, 1.6 * w, 2.5 * w]
    for f in fs:
        try:
            m = init_from_homography(H, np.ones(inl.sum(), bool), Gc[inl], w, h, f, z_plane)
            m.Xc += G0[0]; m.Yc += G0[1]
            candidates.append((f"homographie f0={f:.0f}", m))
        except Exception as e:  # pragma: no cover
            print(f"[fit] init f0={f:.0f} échouée : {e}")

    # --- paramètres imposés (ex. internes d'une autre calibration) ---
    if fixed:
        names, vals = list(fixed.keys()), list(fixed.values())
        candidates = [(n, m.with_vector(names, vals)) for n, m in candidates]
        free = [n for n in free if n not in fixed]
        free_nodist = [n for n in free_nodist if n not in fixed]

    # --- raffinement de chaque candidat, on garde le meilleur coût robuste ---
    best = None
    for name, m0 in candidates:
        try:
            hk = dict(horizon=horizon, horizon_w=horizon_w)
            m1, _ = refine(m0, G[inl], uv[inl], free_nodist, z_plane, loss="soft_l1",
                           f_scale=3 * f_scale, priors=priors, prior_px=prior_px, bounds=bounds, **hk)
            m2, r2 = refine(m1, G, uv, free, z_plane, loss="soft_l1", f_scale=f_scale,
                            priors=priors, prior_px=prior_px, bounds=bounds, verbose=verbose, **hk)
        except Exception as e:  # pragma: no cover
            print(f"[fit] candidat '{name}' échoué : {e}")
            continue
        cost = _robust_cost(m2, G, uv, z_plane)
        if verbose > 0:
            print(f"[fit] {name:28s} -> médiane {cost:8.2f} px   f={m2.f:.0f} h={m2.Zc:.1f}")
        if best is None or cost < best[0]:
            best = (cost, name, m2, r2)
    if best is None:
        raise RuntimeError("Calibration impossible : aucun point de départ n'a pu être raffiné "
                           "(vérifiez les paires et les paramètres libres/imposés).")
    cost, name, model, res = best
    if verbose >= 0:
        print(f"[fit] meilleur départ : {name} (médiane {cost:.2f} px)")

    # --- masque d'inliers sur le modèle complet, puis ajustement final ---
    inl = robust_inliers(model, G, uv, z_plane)
    model, res = refine(model, G[inl], uv[inl], free, z_plane, loss="linear",
                        priors=priors, prior_px=prior_px, bounds=bounds,
                        horizon=horizon, horizon_w=horizon_w)
    model.yaw = float((model.yaw + 180) % 360 - 180)
    if res.at_bound:
        print(f"[fit] ATTENTION : paramètres bloqués à une borne : {res.at_bound}. "
              f"Le problème est mal contraint : fixez-les (retirez-les de --free) ou "
              f"donnez un a priori (--prior-*).")
    return model, inl, res


def robust_inliers(model, ground, uv, z_plane=0.0, nsig=3.5):
    """Inliers = résidus < médiane + nsig * (1.4826 * MAD)."""
    e_px = errors(model, ground, uv, z_plane)[0]
    mad = 1.4826 * np.median(np.abs(e_px - np.median(e_px))) + 1e-9
    return e_px < np.median(e_px) + nsig * mad


# ----------------------------------------------------------------------------
# 4. validation
# ----------------------------------------------------------------------------
def errors(model, ground, uv, z_plane=0.0):
    """Erreurs par point : pixels (reprojection), mètres (rétro-projection au sol),
    et distance horizontale caméra->point."""
    G = np.asarray(ground, float).reshape(-1, 2)
    uv = np.asarray(uv, float).reshape(-1, 2)
    pred, _ = model.project_xy(G, z_plane)
    e_px = np.linalg.norm(pred - uv, axis=1)
    P, ok = model.image_to_ground(uv, z_plane)
    e_m = np.linalg.norm(P[:, :2] - G[:, :2], axis=1)
    e_m[~ok | ~np.isfinite(e_m)] = np.inf
    dist = np.linalg.norm(G[:, :2] - model.C()[:2], axis=1)
    return e_px, e_m, dist


def leave_one_out(model, ground, uv, free=DEFAULT_FREE, z_plane=0.0, f_scale=5.0, **kw):
    """Ré-estime sans chaque point à tour de rôle : erreur de généralisation honnête."""
    G = np.asarray(ground, float).reshape(-1, 2)
    uv = np.asarray(uv, float).reshape(-1, 2)
    n = len(uv)
    e_px, e_m = np.zeros(n), np.zeros(n)
    for i in range(n):
        keep = np.arange(n) != i
        m_i, _ = refine(model, G[keep], uv[keep], free, z_plane, f_scale=f_scale, **kw)
        a, b, _ = errors(m_i, G[i:i + 1], uv[i:i + 1], z_plane)
        e_px[i], e_m[i] = a[0], b[0]
    return e_px, e_m


def compare_distortion_models(ground, uv, model, base_free, z_plane=0.0, **kw):
    """Compare quelques jeux de coefficients de distorsion par erreur leave-one-out."""
    base = [n for n in base_free if n not in DIST_NAMES]
    variants = {"aucune": [], "k1": ["k1"], "k1,k2": ["k1", "k2"],
                "k1,k2,k3": ["k1", "k2", "k3"], "k1,k2,p1,p2": ["k1", "k2", "p1", "p2"]}
    out = {}
    G = np.asarray(ground, float).reshape(-1, 2)
    for name, ks in variants.items():
        free = base + ks
        m0 = model.with_vector(list(DIST_NAMES), [0, 0, 0, 0, 0])
        m, _ = refine(m0, G, uv, free, z_plane, **kw)
        e_px, e_m = leave_one_out(m, G, uv, free, z_plane, **kw)
        out[name] = dict(model=m, loo_px=float(np.median(e_px)), loo_m=float(np.median(e_m)),
                         rms_px=float(np.sqrt(np.mean(errors(m, G, uv, z_plane)[0] ** 2))))
    return out


def report(model, ground, uv, inl=None, z_plane=0.0, loo=None, horizon=None):
    e_px, e_m, dist = errors(model, ground, uv, z_plane)
    lines = [str(model), ""]
    if horizon is not None and len(horizon):
        hr = model.horizon_residual_px(horizon)
        lines.append(f"Horizon : {len(hr)} points, résidu moyen {np.mean(np.abs(hr)):.1f} px "
                     f"(abaissement courbure terrestre {np.degrees(model.horizon_dip()):.2f}°), "
                     f"horizon au centre image à y = {model.cy - model.f * np.tan(np.radians(-model.pitch)):.0f}")
        lines.append("")
    lines.append(f"{'#':>3} {'dist(m)':>8} {'err px':>8} {'err m':>8}" +
                 (f" {'LOO px':>8} {'LOO m':>8}" if loo is not None else "") + "  inlier")
    for i in range(len(uv)):
        s = f"{i:>3} {dist[i]:8.1f} {e_px[i]:8.2f} {e_m[i]:8.2f}"
        if loo is not None:
            s += (f" {loo[0][i]:8.2f} {loo[1][i]:8.2f}" if np.isfinite(loo[0][i]) else f" {'-':>8} {'-':>8}")
        s += "  " + ("ok" if inl is None or inl[i] else "OUT")
        lines.append(s)
    lines.append("")
    ok = np.ones(len(uv), bool) if inl is None else inl
    lines.append(f"Inliers ({ok.sum()}/{len(uv)}) : RMS px = {np.sqrt(np.mean(e_px[ok]**2)):.2f}   "
                 f"médiane px = {np.median(e_px[ok]):.2f}   médiane m = {np.median(e_m[ok]):.2f}   "
                 f"max m = {np.max(e_m[ok]):.2f}")
    if loo is not None:
        lines.append(f"Leave-one-out : médiane px = {np.nanmedian(loo[0]):.2f}   "
                     f"médiane m = {np.nanmedian(loo[1]):.2f}   p90 m = {np.nanpercentile(loo[1], 90):.2f}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 5. calibration jointe multi-sites : internes partagés, une pose par site
# ----------------------------------------------------------------------------
POSE_NAMES = ["Xc", "Yc", "Zc", "yaw", "pitch", "roll"]
INTR_NAMES = ["f", "cx", "cy", "k1", "k2", "k3", "p1", "p2"]


def _joint_models(base, x, free_intr, free_pose, groups=None, free_group=()):
    """Reconstruit les modèles depuis le vecteur joint.
    Disposition : [internes partagés] [params de groupe × n_groupes] [params par image × n_images].
    `groups[i]` = indice du groupe (= caméra) de l'image i ; `free_group` = paramètres communs
    aux images d'un même groupe (typiquement Xc, Yc, Zc : la caméra ne fait que tourner)."""
    free_intr, free_pose, free_group = list(free_intr), list(free_pose), list(free_group)
    ni, ng, npz = len(free_intr), len(free_group), len(free_pose)
    groups = [0] * len(base) if groups is None else list(groups)
    ngr = (max(groups) + 1) if groups else 0
    out = []
    for i, m in enumerate(base):
        names = list(free_intr)
        vals = list(x[:ni])
        if ng:
            g = groups[i]
            names += free_group
            vals += list(x[ni + g * ng: ni + (g + 1) * ng])
        o = ni + ngr * ng + i * npz
        names += free_pose
        vals += list(x[o: o + npz])
        out.append(m.with_vector(names, vals))
    return out


def refine_joint(base, sites, free_intr, free_pose, loss="soft_l1", f_scale=5.0, prior_px=20.0,
                 bounds=None, groups=None, free_group=(), verbose=0):
    """sites : liste de dicts {ground, uv, inl (opt), horizon, horizon_w, priors, z_plane}.
    Retourne (modèles, résultat scipy)."""
    free_intr, free_pose, free_group = list(free_intr), list(free_pose), list(free_group)
    groups = [0] * len(base) if groups is None else list(groups)
    ngr = (max(groups) + 1) if groups else 0
    b = default_bounds(base[0].w, base[0].h); b.update(bounds or {})
    names = free_intr + [n for _ in range(ngr) for n in free_group] + \
            [n for _ in base for n in free_pose]
    lo = np.array([b[n][0] for n in names]); hi = np.array([b[n][1] for n in names])
    x0 = [base[0].get_vector(free_intr)]
    for g in range(ngr):
        members = [m for m, gi in zip(base, groups) if gi == g]
        x0.append(np.median([m.get_vector(free_group) for m in members], axis=0))
    x0 += [m.get_vector(free_pose) for m in base]
    x0 = np.clip(np.concatenate(x0) if len(names) else np.zeros(0), lo + 1e-9, hi - 1e-9)

    def fun(x):
        models = _joint_models(base, x, free_intr, free_pose, groups, free_group)
        parts = []
        for m, s in zip(models, sites):
            inl = s.get("inl", np.ones(len(s["uv"]), bool))
            parts.append(residuals_px(m, s["ground"][inl], s["uv"][inl], s.get("z_plane", 0.0)).ravel())
            hz = s.get("horizon")
            if hz is not None and len(hz):
                parts.append(s.get("horizon_w", 1.0) * m.horizon_residual_px(hz))
            for n, (mu, sig) in (s.get("priors") or {}).items():
                if n in free_pose or n in free_group:
                    parts.append(np.array([(getattr(m, n) - mu) / sig * prior_px]))
        return np.concatenate(parts)

    res = least_squares(fun, x0, method="trf", loss=loss, f_scale=f_scale, bounds=(lo, hi),
                        x_scale="jac", max_nfev=5000, verbose=max(verbose, 0))
    models = _joint_models(base, res.x, free_intr, free_pose, groups, free_group)
    res.at_bound = [n for n, v, l, u in zip(names, res.x, lo, hi)
                    if np.isfinite(l) and (abs(v - l) < 1e-6 * max(1, abs(l)) or abs(v - u) < 1e-6 * max(1, abs(u)))]
    return models, res


def fit_joint(sites, w, h, free_intr=("f", "k1"), free_pose=POSE_NAMES, f_scale=5.0, prior_px=20.0,
              bounds=None, groups=None, free_group=(), verbose=0, quiet=False):
    """1) calibration individuelle de chaque image (initialisation),
       2) ajustement joint robuste, 3) inliers par image, 4) ajustement final.
    `groups` + `free_group` permettent de partager des paramètres au sein d'une caméra
    (ex. Xc, Yc, Zc communs à toutes les images d'une caméra qui ne fait que tourner)."""
    free_intr, free_pose, free_group = list(free_intr), list(free_pose), list(free_group)
    base = []
    all_free = free_pose + free_group + free_intr
    for i, s in enumerate(sites):
        m, inl, _ = fit(s["ground"], s["uv"], w, h, free=all_free, z_plane=s.get("z_plane", 0.0),
                        priors=s.get("priors"), prior_px=prior_px, bounds=bounds,
                        horizon=s.get("horizon"), horizon_w=s.get("horizon_w", 1.0), f_scale=f_scale,
                        verbose=-1)
        if not quiet:
            print(f"[joint] image {i} seule : {m}")
        base.append(m)
    med = {n: float(np.median([getattr(m, n) for m in base])) for n in free_intr}
    base = [m.with_vector(list(med.keys()), list(med.values())) for m in base]
    kw = dict(groups=groups, free_group=free_group, prior_px=prior_px, bounds=bounds)
    models, _ = refine_joint(base, sites, free_intr, free_pose, loss="soft_l1", f_scale=f_scale,
                             verbose=verbose, **kw)
    for m, s in zip(models, sites):
        s["inl"] = robust_inliers(m, s["ground"], s["uv"], s.get("z_plane", 0.0))
    models, res = refine_joint(models, sites, free_intr, free_pose, loss="linear", **kw)
    for m in models:
        m.yaw = float((m.yaw + 180) % 360 - 180)
    if res.at_bound and not quiet:
        print(f"[joint] ATTENTION : paramètres à une borne : {res.at_bound}")
    return models, res


def cross_validate_sites(sites, w, h, free_intr, free_pose=POSE_NAMES, groups=None, **kw):
    """Pour chaque site : internes estimés sur les autres, pose seule ajustée sur lui.
    Retourne par site (médiane px, médiane m) : l'erreur de généralisation des internes."""
    # Le site testé est seul : les paramètres partagés par caméra (free_group, typiquement
    # Xc, Yc, Zc) doivent être ré-estimés avec sa pose, sinon sa position n'est jamais ajustée.
    free_site = list(free_pose) + [n for n in kw.get("free_group", ()) if n not in free_pose]
    out = []
    for i in range(len(sites)):
        others = [{k: v for k, v in s.items() if k != "inl"} for j, s in enumerate(sites) if j != i]
        g2 = None
        if groups is not None:
            sub = [g for j, g in enumerate(groups) if j != i]
            remap = {g: k for k, g in enumerate(sorted(set(sub)))}
            g2 = [remap[g] for g in sub]
        models, _ = fit_joint(others, w, h, free_intr, free_pose, groups=g2, quiet=True, **kw)
        intr = {n: getattr(models[0], n) for n in free_intr}
        s = sites[i]
        m, inl, _ = fit(s["ground"], s["uv"], w, h, free=free_site, z_plane=s.get("z_plane", 0.0),
                        priors=s.get("priors"), horizon=s.get("horizon"), horizon_w=s.get("horizon_w", 1.0),
                        prior_px=kw.get("prior_px", 20.0), bounds=kw.get("bounds"),
                        f_scale=kw.get("f_scale", 5.0), fixed=intr, verbose=-1)
        e_px, e_m, _ = errors(m, s["ground"], s["uv"], s.get("z_plane", 0.0))
        out.append((float(np.median(e_px[inl])), float(np.median(e_m[inl])), intr))
    return out