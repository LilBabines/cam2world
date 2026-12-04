"""Modèle physique de caméra fixe regardant un plan (plan d'eau / quais).

Repère "sol" : X = est, Y = nord, Z = altitude (mètres). Il est fourni par la couche
de référence (voir layer.py). Repère caméra : convention OpenCV (x droite, y bas, z avant).

Paramètres (tous "tangibles") :
    f          focale en pixels (fx = fy)
    cx, cy     point principal (fixé au centre par défaut)
    Xc, Yc, Zc position de la caméra dans le repère sol (Zc = hauteur au-dessus du datum Z=0)
    yaw        cap de l'axe optique, degrés, horaire depuis le nord (0 = nord, 90 = est)
    pitch      tangage, degrés, négatif = regarde vers le bas
    roll       roulis autour de l'axe optique, degrés
    k1,k2,k3   distorsion radiale (Brown), p1,p2 tangentielle
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields

import cv2
import numpy as np

PARAM_NAMES = ["f", "cx", "cy", "Xc", "Yc", "Zc", "yaw", "pitch", "roll",
               "k1", "k2", "k3", "p1", "p2"]

# Axes caméra exprimés dans le repère sol quand yaw = pitch = roll = 0 :
# x_cam (droite) = est, y_cam (bas) = -Z, z_cam (avant) = nord.
_R_BASE = np.array([[1., 0., 0.],
                    [0., 0., 1.],
                    [0., -1., 0.]])

# cv2.undistortPoints s'arrête par défaut après 5 itérations : avec une forte distorsion
# l'inversion n'a pas convergé aux bords de l'image (dizaines de pixels d'erreur).
_UNDIST_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)


def _undistort_points(uv, K, dist):
    """Pixels (N,1,2) -> coordonnées normalisées sans distorsion, itéré jusqu'à convergence."""
    if hasattr(cv2, "undistortPointsIter"):                                  # OpenCV 4
        return cv2.undistortPointsIter(uv, K, dist, None, None, _UNDIST_CRIT)
    return cv2.undistortPoints(uv, K, dist, None, None, None, _UNDIST_CRIT)  # OpenCV >= 5


def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def ypr_to_R(yaw_deg, pitch_deg, roll_deg):
    """Rotation caméra -> sol (colonnes = axes caméra exprimés dans le sol)."""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    return rot_z(-y) @ _R_BASE @ rot_x(p) @ rot_z(r)


def R_to_ypr(R_c2w):
    """Inverse de ypr_to_R. Retourne (yaw, pitch, roll) en degrés."""
    fwd = R_c2w[:, 2]
    yaw = np.arctan2(fwd[0], fwd[1])
    pitch = np.arcsin(np.clip(fwd[2], -1, 1))
    R_noroll = rot_z(-yaw) @ _R_BASE @ rot_x(pitch)
    Rr = R_noroll.T @ R_c2w
    roll = np.arctan2(Rr[1, 0], Rr[0, 0])
    return tuple(np.rad2deg([yaw, pitch, roll]))


@dataclass
class CameraModel:
    w: int
    h: int
    f: float
    Xc: float
    Yc: float
    Zc: float
    yaw: float
    pitch: float
    roll: float
    cx: float = None
    cy: float = None
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0

    def __post_init__(self):
        if self.cx is None:
            self.cx = (self.w - 1) / 2.0
        if self.cy is None:
            self.cy = (self.h - 1) / 2.0

    # ---------- OpenCV pieces ----------
    def K(self):
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.]])

    def dist(self):
        return np.array([self.k1, self.k2, self.p1, self.p2, self.k3])

    def R_c2w(self):
        return ypr_to_R(self.yaw, self.pitch, self.roll)

    def C(self):
        return np.array([self.Xc, self.Yc, self.Zc])

    def rvec_tvec(self):
        R_w2c = self.R_c2w().T
        tvec = -R_w2c @ self.C()
        rvec, _ = cv2.Rodrigues(R_w2c)
        return rvec, tvec

    # ---------- projections ----------
    def fold_radius(self):
        """Rayon normalisé au-delà duquel le polynôme radial cesse d'être monotone
        (la distorsion 'se replie') : projections invalides au-delà."""
        # d/dr [r (1 + k1 r² + k2 r⁴ + k3 r⁶)] = 1 + 3k1 r² + 5k2 r⁴ + 7k3 r⁶ = 0, en s = r²
        roots = np.roots([7 * self.k3, 5 * self.k2, 3 * self.k1, 1.0]) if (self.k1 or self.k2 or self.k3) else []
        pos = [r.real for r in roots if abs(r.imag) < 1e-9 and r.real > 0]
        return float(np.sqrt(min(pos))) if pos else np.inf

    def project(self, P_world):
        """Points sol (N,3) -> pixels (N,2). Masque 'valide' = devant la caméra et dans le
        domaine monotone de la distorsion."""
        P = np.asarray(P_world, float).reshape(-1, 3)
        rvec, tvec = self.rvec_tvec()
        Pc = self.R_c2w().T @ (P - self.C()).T
        depth = Pc[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.sqrt(Pc[0] ** 2 + Pc[1] ** 2) / depth
        valid = (depth > 0) & (r < self.fold_radius())
        uv, _ = cv2.projectPoints(P.reshape(-1, 1, 3), rvec, tvec, self.K(), self.dist())
        return uv.reshape(-1, 2), valid

    def project_xy(self, XY, z_plane=0.0):
        XY = np.asarray(XY, float).reshape(-1, 2)
        z = np.broadcast_to(np.asarray(z_plane, float), (len(XY),))
        P = np.column_stack([XY, z])
        return self.project(P)

    def normalized(self, uv):
        """Pixels (N,2) -> coordonnées normalisées sans distorsion (N,2) + masque 'valide'.
        Un pixel est invalide quand le modèle de distorsion ne peut pas l'atteindre (au-delà
        du repli) : on le détecte en re-déformant le résultat et en comparant au pixel donné."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if len(uv) == 0:
            return np.zeros((0, 2)), np.zeros(0, bool)
        xn = _undistort_points(uv.reshape(-1, 1, 2), self.K(), self.dist()).reshape(-1, 2)
        x, y = xn[:, 0], xn[:, 1]
        with np.errstate(over="ignore", invalid="ignore"):
            r2 = x * x + y * y
            rad = 1 + r2 * (self.k1 + r2 * (self.k2 + r2 * self.k3))
            xd = x * rad + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
            yd = y * rad + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
            err = np.hypot(xd * self.f + self.cx - uv[:, 0], yd * self.f + self.cy - uv[:, 1])
            ok = np.isfinite(err) & (err < 0.5) & (np.sqrt(r2) < self.fold_radius())
        return xn, ok

    def image_to_ground(self, uv, z_plane=0.0):
        """Pixels (N,2) -> intersection du rayon avec le plan Z = z_plane. (N,3) + masque valide."""
        xn, ok = self.normalized(uv)
        d_cam = np.column_stack([xn, np.ones(len(xn))])
        d_world = (self.R_c2w() @ d_cam.T).T
        C = self.C()
        z_plane = np.broadcast_to(np.asarray(z_plane, float), (len(xn),))
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (z_plane - C[2]) / d_world[:, 2]
        valid = ok & np.isfinite(t) & (t > 0)
        P = C + t[:, None] * d_world
        return P, valid

    R_EARTH_EFF = 7.43e6  # rayon terrestre effectif (réfraction incluse), m

    def horizon_dip(self):
        """Abaissement de l'horizon marin sous l'horizontale (rad), dû à la courbure terrestre."""
        return float(np.sqrt(2.0 * max(self.Zc, 0.0) / self.R_EARTH_EFF))

    def horizon_residual_px(self, uv):
        """Pour des pixels pointés sur la ligne d'horizon : élévation du rayon au-dessus de
        l'horizon marin, convertie en pixels (0 si le modèle est cohérent)."""
        uv = np.asarray(uv, float).reshape(-1, 2)
        if len(uv) == 0:
            return np.zeros(0)
        xn, _ = self.normalized(uv)
        d = (self.R_c2w() @ np.column_stack([xn, np.ones(len(xn))]).T).T
        elev = np.arcsin(np.clip(d[:, 2] / np.linalg.norm(d, axis=1), -1, 1))
        return (elev + self.horizon_dip()) * self.f

    def horizon_curve(self, n=200):
        """Ligne d'horizon dans l'image (avec distorsion) : (u, v) triés par u, dans le cadre."""
        az = np.deg2rad(np.linspace(-180, 180, 3601))
        dip = self.horizon_dip()
        d = np.column_stack([np.sin(az) * np.cos(dip), np.cos(az) * np.cos(dip),
                             -np.sin(dip) * np.ones_like(az)])
        P = self.C() + 5e4 * d  # points très lointains
        uv, ok = self.project(P)
        ok &= (uv[:, 0] >= -0.05 * self.w) & (uv[:, 0] <= 1.05 * self.w) & \
              (uv[:, 1] >= -0.05 * self.h) & (uv[:, 1] <= 1.05 * self.h)
        uv = uv[ok]
        return uv[np.argsort(uv[:, 0])]

    def horizon_row(self, cols=None):
        """Ligne d'horizon approximative (pixels y) pour quelques colonnes (sans distorsion)."""
        if cols is None:
            cols = np.linspace(0, self.w - 1, 5)
        R = self.R_c2w().T  # world -> cam
        rows = []
        for c in cols:
            # direction sol horizontale telle que sa projection tombe sur la colonne c
            # on résout numériquement : balaye les azimuts
            az = np.deg2rad(np.linspace(-180, 180, 3601))
            d = np.column_stack([np.sin(az), np.cos(az), np.zeros_like(az)])
            dc = (R @ d.T).T
            ok = dc[:, 2] > 1e-6
            u = self.f * dc[ok, 0] / dc[ok, 2] + self.cx
            v = self.f * dc[ok, 1] / dc[ok, 2] + self.cy
            i = np.argmin(np.abs(u - c))
            rows.append(v[i])
        return np.array(cols), np.array(rows)

    # ---------- parameter vector ----------
    def get_vector(self, names):
        return np.array([getattr(self, n) for n in names], float)

    def with_vector(self, names, values):
        d = asdict(self)
        for n, v in zip(names, values):
            d[n] = float(v)
        return CameraModel(**d)

    # ---------- io ----------
    def to_dict(self):
        return {k: (float(v) if isinstance(v, (np.floating, float)) else v)
                for k, v in asdict(self).items()}

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            d = json.load(fh)
        keys = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in keys})

    def __str__(self):
        return (f"f={self.f:.1f}px  cx,cy=({self.cx:.1f},{self.cy:.1f})  "
                f"pos=({self.Xc:.2f}, {self.Yc:.2f}) h={self.Zc:.2f}m  "
                f"yaw={self.yaw:.2f}° pitch={self.pitch:.2f}° roll={self.roll:.2f}°  "
                f"k=({self.k1:.4f}, {self.k2:.4f}, {self.k3:.4f}) p=({self.p1:.4f}, {self.p2:.4f})")
