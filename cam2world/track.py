"""Transport des paires d'une image à l'autre (micro-déplacements de la caméra).

La caméra bouge de quelques pixels à quelques dizaines de pixels entre deux prises. On estime
la transformation image->image sur les zones fixes (rochers, côte) par appariement de points
d'intérêt + RANSAC, puis on applique cette transformation aux points caméra des paires. Les
points de la couche de référence, eux, ne changent jamais.

Modèles disponibles :
    translation  2 ddl  — caméra qui tremble sans tourner
    similarity   4 ddl  — translation + rotation + échelle (défaut, couvre roulis et zoom)
    affine       6 ddl
    homography   8 ddl  — à réserver aux gros déplacements, sinon sur-ajuste
"""
from __future__ import annotations

import cv2
import numpy as np


def _prep(img, max_side=1600):
    """Niveaux de gris réduits pour la détection ; renvoie (image, facteur d'échelle)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    s = min(1.0, max_side / max(g.shape[:2]))
    if s < 1.0:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return g, s


def estimate_image_transform(img_ref, img_new, kind="similarity", nfeatures=8000,
                             ransac_px=3.0, max_side=1600, mask_ref=None, verbose=True):
    """Matrice 3x3 envoyant les pixels de img_ref vers img_new. Retourne (M, n_inliers, n_match)."""
    gr, s = _prep(img_ref, max_side)
    gn, _ = _prep(img_new, max_side)
    mr = None
    if mask_ref is not None:
        mr = cv2.resize(mask_ref, (gr.shape[1], gr.shape[0]), interpolation=cv2.INTER_NEAREST)

    det = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=7)
    k1, d1 = det.detectAndCompute(gr, mr)
    k2, d2 = det.detectAndCompute(gn, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10:
        raise RuntimeError("Pas assez de points d'intérêt : images trop uniformes ou trop différentes.")
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = [m for m, n in bf.knnMatch(d1, d2, k=2) if m.distance < 0.75 * n.distance]
    if len(matches) < 8:
        raise RuntimeError(f"Seulement {len(matches)} appariements : images trop différentes ?")
    p1 = np.float32([k1[m.queryIdx].pt for m in matches])
    p2 = np.float32([k2[m.trainIdx].pt for m in matches])

    if kind == "translation":
        # médiane robuste des décalages, affinée sur les inliers
        d = p2 - p1
        t = np.median(d, axis=0)
        for _ in range(5):
            keep = np.linalg.norm(d - t, axis=1) < max(ransac_px, 3.0)
            if keep.sum() < 4:
                break
            t = d[keep].mean(axis=0)
        M = np.array([[1, 0, t[0]], [0, 1, t[1]], [0, 0, 1.]], float)
        inl = int(keep.sum())
    elif kind == "similarity":
        A, mask = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC,
                                              ransacReprojThreshold=ransac_px, maxIters=5000)
        if A is None:
            raise RuntimeError("Estimation de similitude échouée.")
        M = np.vstack([A, [0, 0, 1.]])
        inl = int(mask.sum())
    elif kind == "affine":
        A, mask = cv2.estimateAffine2D(p1, p2, method=cv2.RANSAC,
                                       ransacReprojThreshold=ransac_px, maxIters=5000)
        if A is None:
            raise RuntimeError("Estimation affine échouée.")
        M = np.vstack([A, [0, 0, 1.]])
        inl = int(mask.sum())
    elif kind == "homography":
        M, mask = cv2.findHomography(p1, p2, cv2.RANSAC, ransac_px, maxIters=5000)
        if M is None:
            raise RuntimeError("Estimation d'homographie échouée.")
        inl = int(mask.sum())
    else:
        raise ValueError(f"kind inconnu : {kind}")

    # remise à l'échelle pleine résolution : M_full = S^-1 M S, S = diag(s, s, 1)
    S = np.diag([s, s, 1.0])
    M = np.linalg.inv(S) @ M @ S
    if verbose:
        print(f"[track] {kind} : {inl}/{len(matches)} appariements retenus — {describe(M)}")
    return M, inl, len(matches)


def apply_transform(M, pts):
    pts = np.asarray(pts, float).reshape(-1, 2)
    if len(pts) == 0:
        return pts
    h = np.column_stack([pts, np.ones(len(pts))]) @ np.asarray(M, float).T
    return h[:, :2] / h[:, 2:]


def describe(M):
    """Résumé lisible d'une transformation (translation, rotation, échelle)."""
    M = np.asarray(M, float)
    tx, ty = M[0, 2], M[1, 2]
    a, b = M[0, 0], M[1, 0]
    scale = float(np.hypot(a, b))
    rot = float(np.degrees(np.arctan2(b, a)))
    return f"translation ({tx:+.1f}, {ty:+.1f}) px, rotation {rot:+.3f}°, échelle {scale:.5f}"


def similarity_matrix(tx=0.0, ty=0.0, rot_deg=0.0, scale=1.0, center=(0.0, 0.0)):
    """Similitude autour d'un centre : rotation et échelle appliquées autour de `center`."""
    c, s = np.cos(np.radians(rot_deg)) * scale, np.sin(np.radians(rot_deg)) * scale
    cx, cy = center
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.]])
    T2 = np.array([[1, 0, cx + tx], [0, 1, cy + ty], [0, 0, 1.]])
    return T2 @ R @ T1
