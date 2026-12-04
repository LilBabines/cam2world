"""Interface de pointage des paires et visualisations.

Le pointage utilise matplotlib plutôt que cv2.imshow : sur une image de 7000 px de large
il faut zoomer/déplacer confortablement, et la toolbar matplotlib le fait nativement.
Tout le calcul reste OpenCV.

Pointage :
    clic gauche image caméra  -> point caméra en attente
    clic gauche image sat     -> complète la paire
    u : annuler (le point en attente, sinon la dernière paire)
    s : sauvegarder      q : sauvegarder et quitter
    Zoom/pan : outils de la toolbar (le clic n'ajoute pas de point quand un outil est actif)
Si un modèle est fourni, le clic caméra affiche la position prédite sur le sat (aide au pointage).
"""
from __future__ import annotations

import json

import cv2
import numpy as np


def _bgr2rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _interactive_pyplot():
    """Importe pyplot avec un backend interactif, ou explique quoi installer."""
    import os
    import matplotlib
    if os.environ.get("MPLBACKEND", "").lower() == "agg":
        del os.environ["MPLBACKEND"]  # une variable héritée force le mode sans fenêtre
    # opencv-python (non headless) embarque son propre Qt et pointe cette variable vers ses
    # plugins : PyQt5 planterait ("Could not load the Qt platform plugin xcb"). On l'efface.
    for var in ("QT_QPA_PLATFORM_PLUGIN_PATH", "QT_PLUGIN_PATH"):
        if "cv2" in os.environ.get(var, ""):
            del os.environ[var]
    for backend in ("TkAgg", "QtAgg", "Qt5Agg", "GTK3Agg", "WXAgg", "MacOSX"):
        try:
            matplotlib.use(backend, force=True)
            import matplotlib.pyplot as plt
            plt.figure(); plt.close()  # vérifie que la fenêtre peut être créée
            return plt
        except Exception:
            continue
    raise SystemExit(
        "Aucun backend graphique matplotlib disponible.\n"
        "Installez-en un :  sudo apt install python3-tk   (ou)   pip install PyQt5\n"
        "Si Qt plante avec un message 'xcb' : pip uninstall opencv-python && "
        "pip install opencv-python-headless\n"
        "puis relancez. (Sous WSL/ssh il faut aussi un serveur X ou WSLg.)")


# ----------------------------------------------------------------------------
# fichier de paires
# ----------------------------------------------------------------------------
def load_pairs(path):
    with open(path) as fh:
        d = json.load(fh)
    pairs = d.get("pairs", [])
    uv = np.array([p["cam"] for p in pairs], float).reshape(-1, 2)
    sat_px = np.array([p["sat_px"] for p in pairs], float).reshape(-1, 2)
    d["horizon"] = np.array(d.get("horizon", []), float).reshape(-1, 2)
    return uv, sat_px, d


def save_pairs(path, uv, sat_px, meta=None, horizon=None):
    d = dict(meta or {})
    d["pairs"] = [{"cam": [float(a), float(b)], "sat_px": [float(c), float(e)]}
                  for (a, b), (c, e) in zip(uv, sat_px)]
    if horizon is not None:
        d["horizon"] = [[float(a), float(b)] for a, b in np.asarray(horizon, float).reshape(-1, 2)]
    with open(path, "w") as fh:
        json.dump(d, fh, indent=2)


# ----------------------------------------------------------------------------
# pointage interactif
# ----------------------------------------------------------------------------
class PairPicker:
    def __init__(self, cam_img, sat, out_path, pairs=None, model=None, z_plane=0.0, horizon=None,
                 meta=None):
        self.meta = {k: v for k, v in (meta or {}).items() if k not in ("pairs", "horizon")}
        plt = _interactive_pyplot()
        self.plt = plt
        self.sat = sat
        self.out = out_path
        self.model = model
        self.z_plane = z_plane
        self.pairs = [(tuple(a), tuple(b)) for a, b in zip(*pairs)] if pairs else []
        self.horizon = [tuple(h) for h in np.asarray(horizon if horizon is not None else [], float).reshape(-1, 2)]
        self.horizon_mode = False
        self.pending = None

        self.fig, (self.ax_cam, self.ax_sat) = plt.subplots(1, 2, figsize=(18, 8))
        self.fig.canvas.manager.set_window_title("cam2world — pointage")
        self.ax_cam.imshow(_bgr2rgb(cam_img))
        self.ax_sat.imshow(_bgr2rgb(sat.img))
        self.ax_cam.set_title("Caméra")
        self.ax_sat.set_title("Satellite")
        for ax in (self.ax_cam, self.ax_sat):
            ax.set_axis_off()
        self.art_cam = self.ax_cam.plot([], [], "o", mfc="none", mec="yellow", mew=1.5, ms=8)[0]
        self.art_sat = self.ax_sat.plot([], [], "o", mfc="none", mec="yellow", mew=1.5, ms=8)[0]
        self.art_pend = self.ax_cam.plot([], [], "+", color="red", ms=14, mew=2)[0]
        self.art_pred = self.ax_sat.plot([], [], "x", color="cyan", ms=12, mew=2)[0]
        self.art_hz = self.ax_cam.plot([], [], "v", color="orange", ms=9)[0]
        self.labels = []
        if model is not None:
            self._draw_horizon()
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self._redraw()
        self.fig.suptitle(self._status())
        plt.tight_layout()
        plt.show()

    def _status(self):
        mode = "MODE HORIZON (h pour sortir)" if self.horizon_mode else "h: mode horizon"
        return (f"{len(self.pairs)} paires, {len(self.horizon)} pts horizon — clic caméra puis clic sat | "
                f"{mode} | u: annuler | s: sauver | q: sauver+quitter"
                + ("  [point caméra en attente]" if self.pending else ""))

    def _draw_horizon(self):
        cols, rows = self.model.horizon_row(np.linspace(0, self.model.w - 1, 20))
        self.ax_cam.plot(cols, rows, "--", color="orange", lw=1, label="horizon")

    def _redraw(self):
        for t in self.labels:
            t.remove()
        self.labels = []
        if self.pairs:
            c = np.array([p[0] for p in self.pairs])
            s = np.array([p[1] for p in self.pairs])
            self.art_cam.set_data(c[:, 0], c[:, 1])
            self.art_sat.set_data(s[:, 0], s[:, 1])
            for i, (pc, ps) in enumerate(zip(c, s)):
                self.labels.append(self.ax_cam.annotate(str(i), pc, color="yellow", fontsize=8,
                                                        xytext=(4, 4), textcoords="offset points"))
                self.labels.append(self.ax_sat.annotate(str(i), ps, color="yellow", fontsize=8,
                                                        xytext=(4, 4), textcoords="offset points"))
        else:
            self.art_cam.set_data([], [])
            self.art_sat.set_data([], [])
        hz = np.array(self.horizon).reshape(-1, 2)
        self.art_hz.set_data(hz[:, 0], hz[:, 1])
        if self.pending is not None:
            self.art_pend.set_data([self.pending[0]], [self.pending[1]])
            if self.model is not None:
                P, ok = self.model.image_to_ground(np.array(self.pending), self.z_plane)
                if ok[0]:
                    px = self.sat.ground_to_pixel(P[:, :2])[0]
                    self.art_pred.set_data([px[0]], [px[1]])
                else:
                    self.art_pred.set_data([], [])
        else:
            self.art_pend.set_data([], [])
            self.art_pred.set_data([], [])
        self.fig.suptitle(self._status())
        self.fig.canvas.draw_idle()

    def on_click(self, ev):
        tb = getattr(self.fig.canvas, "toolbar", None)
        if tb is not None and getattr(tb, "mode", ""):
            return  # zoom/pan actif
        if ev.button != 1 or ev.xdata is None:
            return
        if ev.inaxes is self.ax_cam and self.horizon_mode:
            self.horizon.append((ev.xdata, ev.ydata))
        elif ev.inaxes is self.ax_cam:
            self.pending = (ev.xdata, ev.ydata)
        elif ev.inaxes is self.ax_sat and self.pending is not None:
            self.pairs.append((self.pending, (ev.xdata, ev.ydata)))
            self.pending = None
        self._redraw()

    def on_key(self, ev):
        if ev.key == "h":
            self.horizon_mode = not self.horizon_mode
            self._redraw()
        elif ev.key == "u":
            if self.horizon_mode and self.horizon:
                self.horizon.pop()
            elif self.pending is not None:
                self.pending = None
            elif self.pairs:
                self.pairs.pop()
            self._redraw()
        elif ev.key in ("s", "q"):
            self.save()
            if ev.key == "q":
                self.plt.close(self.fig)

    def save(self):
        uv = np.array([p[0] for p in self.pairs]).reshape(-1, 2)
        sp = np.array([p[1] for p in self.pairs]).reshape(-1, 2)
        md = dict(self.meta); md["sat_image"] = md.get("sat_image") or self.sat.path
        save_pairs(self.out, uv, sp, md, horizon=self.horizon)
        print(f"[pick] {len(self.pairs)} paires, {len(self.horizon)} pts horizon sauvés dans {self.out}")


# ----------------------------------------------------------------------------
# visualisations
# ----------------------------------------------------------------------------
def plot_residuals(cam_img, sat, model, uv, sat_px, inl=None, z_plane=0.0, out=None,
                   show=True, grid_step_m=None, max_dist=None, horizon=None, grid_align="cam"):
    """Deux panneaux : (1) caméra avec points, reprojections, vecteurs d'erreur et grille
    métrique au sol projetée ; (2) satellite avec points, rétro-projections, position caméra,
    même grille (droite par construction) et contour de l'empreinte de l'image."""
    if show:
        plt = _interactive_pyplot()
    else:
        import matplotlib.pyplot as plt
    from . import calib

    ground = sat.pixel_to_ground(sat_px)
    e_px, e_m, dist = calib.errors(model, ground, uv, z_plane)
    pred, _ = model.project_xy(ground, z_plane)
    back, okb = model.image_to_ground(uv, z_plane)
    back_px = sat.ground_to_pixel(back[:, :2])
    ok = np.ones(len(uv), bool) if inl is None else inl

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 9))
    ax1.imshow(_bgr2rgb(cam_img))
    ax1.plot(uv[ok, 0], uv[ok, 1], "o", mfc="none", mec="yellow", ms=7, label="pointé")
    ax1.plot(uv[~ok, 0], uv[~ok, 1], "s", mfc="none", mec="red", ms=9, label="rejeté")
    ax1.plot(pred[:, 0], pred[:, 1], "+", color="cyan", ms=9, label="reprojeté")
    for i in range(len(uv)):
        ax1.annotate(f"{i}\n{e_px[i]:.0f}px", uv[i], color="yellow", fontsize=7,
                     xytext=(5, -12), textcoords="offset points")
        # vecteur d'erreur amplifié x10 pour être visible
        ax1.arrow(uv[i, 0], uv[i, 1], 10 * (pred[i, 0] - uv[i, 0]), 10 * (pred[i, 1] - uv[i, 1]),
                  color="magenta", width=2, head_width=25, length_includes_head=True)
    hc = model.horizon_curve()
    if len(hc):
        ax1.plot(hc[:, 0], hc[:, 1], "--", color="orange", lw=1.2, label="horizon (modèle)")
    if horizon is not None and len(horizon):
        hz = np.asarray(horizon).reshape(-1, 2)
        ax1.plot(hz[:, 0], hz[:, 1], "v", color="orange", ms=8, label="horizon (pointé)")
    step = draw_ground_grid(ax1, ax2, model, sat, z_plane, grid_step_m, max_dist, align=grid_align)
    ax1.set_xlim(0, model.w); ax1.set_ylim(model.h, 0)
    ax1.set_title(f"Caméra — flèches = erreur ×10 — grille sol {step:g} m")
    ax1.legend(loc="lower right", fontsize=8)

    ax2.imshow(_bgr2rgb(sat.img))
    ax2.plot(sat_px[ok, 0], sat_px[ok, 1], "o", mfc="none", mec="yellow", ms=7, label="pointé")
    ax2.plot(sat_px[~ok, 0], sat_px[~ok, 1], "s", mfc="none", mec="red", ms=9, label="rejeté")
    ax2.plot(back_px[okb, 0], back_px[okb, 1], "+", color="cyan", ms=9, label="rétro-projeté")
    for i in range(len(uv)):
        ax2.annotate(f"{i}\n{e_m[i]:.2f}m", sat_px[i], color="yellow", fontsize=7,
                     xytext=(5, -12), textcoords="offset points")
    cam_px = sat.ground_to_pixel(model.C()[:2])[0]
    ax2.plot(cam_px[0], cam_px[1], "*", color="red", ms=16, label="caméra")
    _draw_footprint(ax2, model, sat, z_plane, max_dist)
    ax2.set_xlim(0, sat.w); ax2.set_ylim(sat.h, 0)
    ax2.set_title(f"Satellite — grille sol {step:g} m, contour = bord de l'image caméra")
    ax2.legend(loc="lower right", fontsize=8)
    fig.suptitle(str(model), fontsize=9)
    plt.tight_layout()
    if out:
        fig.savefig(out, dpi=120)
        print(f"[viz] figure sauvée : {out}")
    if show:
        plt.show()
    return fig


def draw_ground_grid(ax_cam, ax_sat, model, sat, z_plane=0.0, step=None, max_dist=None,
                     color="lime", align="cam"):
    """Grille métrique au sol, pas `step` m. align="cam" : lignes parallèles et perpendiculaires
    à l'axe optique, centrées sur la caméra ; align="north" : axes est/nord du repère sol.
    Droite sur le satellite ; projetée (perspective + distorsion) dans l'image caméra."""
    if max_dist is None:
        max_dist = 40 * model.Zc
    corners = sat.pixel_to_ground([[0, 0], [sat.w, 0], [0, sat.h], [sat.w, sat.h]])
    x0, x1 = corners[:, 0].min(), corners[:, 0].max()
    y0, y1 = corners[:, 1].min(), corners[:, 1].max()
    span = max(x1 - x0, y1 - y0)
    if step is None:
        step = float(10 ** np.floor(np.log10(span / 15)))
        if span / step > 30:
            step *= 2
    n = 400
    C = model.C()[:2]
    if align == "cam":
        yw = np.deg2rad(model.yaw)
        fwd = np.array([np.sin(yw), np.cos(yw)])
        rgt = np.array([np.cos(yw), -np.sin(yw)])
        L = min(max_dist, 1.5 * span)
        ds = np.arange(0, L + step, step)                       # distances le long de l'axe
        ls = np.arange(-np.ceil(L / step) * step, L + step, step)  # décalages latéraux
        lines = [C + np.outer(np.linspace(0, L, n), fwd) + l * rgt for l in ls]
        lines += [C + d * fwd + np.outer(np.linspace(-L, L, n), rgt) for d in ds]
    else:
        xs = np.arange(np.floor(x0 / step) * step, x1 + step, step)
        ys = np.arange(np.floor(y0 / step) * step, y1 + step, step)
        lines = [np.column_stack([np.full(n, x), np.linspace(y0, y1, n)]) for x in xs]
        lines += [np.column_stack([np.linspace(x0, x1, n), np.full(n, y)]) for y in ys]
    for L in lines:
        px = sat.ground_to_pixel(L)
        inside = (px[:, 0] >= 0) & (px[:, 0] < sat.w) & (px[:, 1] >= 0) & (px[:, 1] < sat.h)
        if not inside.any():
            continue
        pxm = np.where(inside[:, None], px, np.nan)
        ax_sat.plot(pxm[:, 0], pxm[:, 1], "-", color=color, lw=0.6, alpha=0.6)
        uv, ok = model.project_xy(L, z_plane)
        ok &= (np.linalg.norm(L - C, axis=1) < max_dist)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < model.w) & (uv[:, 1] >= 0) & (uv[:, 1] < model.h)
        uvm = np.where(ok[:, None], uv, np.nan)  # NaN coupe la ligne aux zones invalides
        ax_cam.plot(uvm[:, 0], uvm[:, 1], "-", color=color, lw=0.8, alpha=0.8)
    return step


def _draw_footprint(ax, model, sat, z_plane, max_dist=None, color="orange"):
    """Contour de l'image caméra (ses 4 bords) rétro-projeté au sol, limité à max_dist."""
    if max_dist is None:
        max_dist = 40 * model.Zc
    corners = sat.pixel_to_ground([[0, 0], [sat.w, sat.h]])
    max_dist = min(max_dist, 1.5 * np.linalg.norm(corners[1] - corners[0]))
    w, h = model.w - 1, model.h - 1
    n = 200
    border = np.vstack([np.column_stack([np.linspace(0, w, n), np.zeros(n)]),
                        np.column_stack([np.full(n, w), np.linspace(0, h, n)]),
                        np.column_stack([np.linspace(w, 0, n), np.full(n, h)]),
                        np.column_stack([np.zeros(n), np.linspace(h, 0, n)])])
    P, ok = model.image_to_ground(border, z_plane)
    ok &= np.linalg.norm(P[:, :2] - model.C()[:2], axis=1) < max_dist
    px = sat.ground_to_pixel(P[:, :2])
    px = np.where(ok[:, None], px, np.nan)
    kw = dict(label="bord image caméra") if color == "orange" else {}
    ax.plot(px[:, 0], px[:, 1], "-", color=color, lw=1.5, alpha=0.9, **kw)


def ortho_warp(cam_img, model, sat, z_plane=0.0, max_dist=None, roi=None, alpha=0.6):
    """Projette la photo caméra sur la grille satellite (cv2.remap).
    Retourne (ortho BGR, masque validité, superposition sur le sat).
    roi = (col0, row0, col1, row1) en pixels sat pour limiter la zone (par défaut : toute l'image)."""
    if max_dist is None:
        max_dist = 40 * model.Zc
    c0, r0, c1, r1 = roi if roi else (0, 0, sat.w, sat.h)
    cols, rows = np.meshgrid(np.arange(c0, c1), np.arange(r0, r1))
    ground = sat.pixel_to_ground(np.column_stack([cols.ravel(), rows.ravel()]))
    uv, ok = model.project_xy(ground, z_plane)
    dist = np.linalg.norm(ground - model.C()[:2], axis=1)
    ok &= (dist < max_dist)
    ok &= (uv[:, 0] >= 0) & (uv[:, 0] < model.w) & (uv[:, 1] >= 0) & (uv[:, 1] < model.h)
    mapx = np.where(ok, uv[:, 0], -1).astype(np.float32).reshape(cols.shape)
    mapy = np.where(ok, uv[:, 1], -1).astype(np.float32).reshape(cols.shape)
    ortho = cv2.remap(cam_img, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = ok.reshape(cols.shape)
    base = sat.img[r0:r1, c0:c1].copy()
    overlay = base.copy()
    overlay[mask] = (alpha * ortho[mask] + (1 - alpha) * base[mask]).astype(np.uint8)
    return ortho, mask, overlay


def plot_overview(sat, models, sites_uv, sites_satpx, inls=None, z_plane=0.0, out=None,
                  show=False, labels=None, max_dist=None):
    """Vue groupée : un seul panneau satellite, tous les sites superposés.
    Une couleur par site, points pointés (cercles) et rétro-projetés (croix), position de la
    caméra (étoile) et empreinte de son image (trait). Ni grille, ni étiquettes par point."""
    if show:
        plt = _interactive_pyplot()
    else:
        import matplotlib.pyplot as plt
    from . import calib

    n = len(models)
    inls = inls or [None] * n
    labels = labels or [f"site {i}" for i in range(n)]
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(13, 13 * sat.h / sat.w))
    ax.imshow(_bgr2rgb(sat.img))
    for i, (m, uv, spx, inl) in enumerate(zip(models, sites_uv, sites_satpx, inls)):
        col = cmap(i % 10)
        uv = np.asarray(uv, float).reshape(-1, 2)
        spx = np.asarray(spx, float).reshape(-1, 2)
        ok = np.ones(len(uv), bool) if inl is None else np.asarray(inl, bool)
        ground = sat.pixel_to_ground(spx)
        e_px, e_m, _ = calib.errors(m, ground, uv, z_plane)
        back, okb = m.image_to_ground(uv, z_plane)
        bpx = sat.ground_to_pixel(back[:, :2])
        lab = (f"{labels[i]} — {ok.sum()} pts, médiane {np.median(e_px[ok]):.0f} px / "
               f"{np.median(e_m[ok]):.2f} m")
        ax.plot(spx[ok, 0], spx[ok, 1], "o", mfc="none", mec=col, ms=7, mew=1.6, label=lab)
        if (~ok).any():
            ax.plot(spx[~ok, 0], spx[~ok, 1], "s", mfc="none", mec=col, ms=9, mew=1.2, alpha=0.6)
        ax.plot(bpx[okb, 0], bpx[okb, 1], "+", color=col, ms=8, mew=1.6)
        for a, b in zip(spx[okb], bpx[okb]):  # segment pointé -> rétro-projeté
            ax.plot([a[0], b[0]], [a[1], b[1]], "-", color=col, lw=0.8, alpha=0.8)
        cpx = sat.ground_to_pixel(m.C()[:2])[0]
        ax.plot(cpx[0], cpx[1], "*", color=col, ms=18, mec="white", mew=0.8)
        _draw_footprint(ax, m, sat, z_plane, max_dist, color=col)
    ax.set_xlim(0, sat.w); ax.set_ylim(sat.h, 0)
    ax.set_axis_off()
    ax.set_title("Vue groupée — cercles : pointé, croix : rétro-projeté, étoile : caméra")
    ax.legend(loc="lower right", fontsize=9, framealpha=0.85)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=140, bbox_inches="tight")
        print(f"[viz] vue groupée sauvée : {out}")
    if show:
        plt.show()
    return fig