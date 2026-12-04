"""Interface de pointage tkinter (rapide sur de très grandes images).

Rendu : à chaque déplacement on ne redessine que la zone visible, extraite d'une pyramide
d'images pré-réduites et redimensionnée par cv2.resize. Aucun lag même à 7000 px de large.

Commandes :
    clic gauche caméra   -> point caméra en attente
    clic gauche couche   -> complète la paire
    molette              -> zoom autour du curseur (les deux vues)
    clic droit maintenu  -> déplacer la vue
    r                    -> recalibrer la pose sur les points actuels (met à jour la croix
                            "prédit" à droite ; les paramètres internes ne bougent jamais)
    h                    -> mode horizon : les clics caméra pointent la ligne d'horizon marin
    a                    -> mode ajustement en bloc (micro-déplacement de la caméra) :
                            glisser = translater tous les points, flèches = 1 px (Maj = 10 px),
                            [ ] = rotation ∓0.05° (Maj ×10), - + = échelle, 0 = annuler l'ajustement
                            en cours (depuis l'entrée dans le mode)
    f                    -> ajuster l'image entière        u -> annuler
    s                    -> sauvegarder                    q -> sauvegarder et quitter
Si un modèle est fourni : chaque clic caméra affiche en cyan la position prédite sur la couche
de référence et centre la vue dessus.
"""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from .gui import save_pairs
from .track import similarity_matrix, apply_transform


class ZoomCanvas(tk.Canvas):
    """Canvas affichant une grande image BGR avec zoom/pan fluides."""

    def __init__(self, master, img_bgr, on_click=None, on_left_drag=None, **kw):
        super().__init__(master, bg="#202020", highlightthickness=0, **kw)
        self.img = img_bgr
        self.h, self.w = img_bgr.shape[:2]
        self.on_click = on_click
        self.on_left_drag = on_left_drag   # (canvas, dx_img, dy_img, phase) phase: start/move/end
        self._ldrag = None
        self.scale = 1.0           # pixels écran par pixel image
        self.off = np.array([0.0, 0.0])  # coordonnées image du coin haut-gauche du canvas
        self._photo = None
        self._drag = None
        self.markers = []          # liste de dicts {xy, color, label, shape}
        self._pyramid = {1: img_bgr}
        d, im = 1, img_bgr
        while max(im.shape[:2]) > 800:
            im = cv2.resize(im, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            d *= 2
            self._pyramid[d] = im
        self.bind("<Configure>", lambda e: self.after_idle(self.render))
        self.bind("<ButtonPress-1>", self._click)
        self.bind("<B1-Motion>", self._left_move)
        self.bind("<ButtonRelease-1>", self._left_up)
        self.bind("<ButtonPress-3>", self._drag_start)
        self.bind("<B3-Motion>", self._drag_move)
        self.bind("<ButtonPress-2>", self._drag_start)
        self.bind("<B2-Motion>", self._drag_move)
        self.bind("<MouseWheel>", self._wheel)          # Windows / macOS
        self.bind("<Button-4>", lambda e: self._zoom_at(e.x, e.y, 1.25))  # Linux
        self.bind("<Button-5>", lambda e: self._zoom_at(e.x, e.y, 0.8))
        self.bind("<Enter>", lambda e: self.focus_set())
        self._fitted = False

    # ---- transformations ----
    def img_to_canvas(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (xy - self.off) * self.scale

    def canvas_to_img(self, x, y):
        return self.off + np.array([x, y]) / self.scale

    def fit(self):
        W, H = max(self.winfo_width(), 1), max(self.winfo_height(), 1)
        self.scale = min(W / self.w, H / self.h)
        self.off = np.array([(self.w - W / self.scale) / 2, (self.h - H / self.scale) / 2])
        self._fitted = True
        self.render()

    def center_on(self, xy, scale=None):
        W, H = self.winfo_width(), self.winfo_height()
        if scale is not None:
            self.scale = scale
        self.off = np.asarray(xy, float) - np.array([W, H]) / (2 * self.scale)
        self.render()

    # ---- événements ----
    def _click(self, e):
        if self.on_left_drag is not None:
            p = self.canvas_to_img(e.x, e.y)
            self._ldrag = (p, np.array([e.x, e.y], float))
            self.on_left_drag(self, float(p[0]), float(p[1]), 0.0, 0.0, "start")
            return
        if self.on_click is not None:
            x, y = self.canvas_to_img(e.x, e.y)
            if 0 <= x < self.w and 0 <= y < self.h:
                self.on_click(self, float(x), float(y))

    def _left_move(self, e):
        if self._ldrag is None or self.on_left_drag is None:
            return
        p0, _ = self._ldrag
        p = self.canvas_to_img(e.x, e.y)
        self.on_left_drag(self, float(p0[0]), float(p0[1]),
                          float(p[0] - p0[0]), float(p[1] - p0[1]), "move")

    def _left_up(self, e):
        if self._ldrag is not None and self.on_left_drag is not None:
            p0, c0 = self._ldrag
            moved = float(np.hypot(e.x - c0[0], e.y - c0[1]))  # en pixels écran
            p = self.canvas_to_img(e.x, e.y)
            self.on_left_drag(self, float(p0[0]), float(p0[1]),
                              float(p[0] - p0[0]), float(p[1] - p0[1]),
                              "end" if moved > 3 else "click")
        self._ldrag = None

    def nearest(self, xy_list, x, y, max_screen_px=14):
        """Indice du point le plus proche de (x, y) (coords image) à moins de N pixels écran."""
        if not len(xy_list):
            return None
        pts = np.asarray(xy_list, float).reshape(-1, 2)
        d = np.linalg.norm((pts - np.array([x, y])) * self.scale, axis=1)
        i = int(np.argmin(d))
        return i if d[i] <= max_screen_px else None

    def _drag_start(self, e):
        self._drag = (e.x, e.y, self.off.copy())

    def _drag_move(self, e):
        if self._drag is None:
            return
        x0, y0, off0 = self._drag
        self.off = off0 - np.array([e.x - x0, e.y - y0]) / self.scale
        self.render()

    def _wheel(self, e):
        self._zoom_at(e.x, e.y, 1.25 if e.delta > 0 else 0.8)

    def _zoom_at(self, x, y, factor):
        p = self.canvas_to_img(x, y)
        new_scale = float(np.clip(self.scale * factor, 0.01, 40.0))
        self.off = p - np.array([x, y]) / new_scale
        self.scale = new_scale
        self.render()

    # ---- rendu ----
    def render(self):
        W, H = self.winfo_width(), self.winfo_height()
        if W < 2 or H < 2:
            return
        if not self._fitted:
            self.fit()
            return
        # niveau de pyramide : le plus réduit tel que scale*d <= 1
        d = 1
        while d * 2 in self._pyramid and self.scale * d * 2 <= 1.0:
            d *= 2
        src = self._pyramid[d]
        s = self.scale * d  # pixels écran par pixel du niveau choisi
        # zone visible en coordonnées du niveau
        x0 = self.off[0] / d
        y0 = self.off[1] / d
        x1 = x0 + W / s
        y1 = y0 + H / s
        cx0, cy0 = int(max(np.floor(x0), 0)), int(max(np.floor(y0), 0))
        cx1, cy1 = int(min(np.ceil(x1), src.shape[1])), int(min(np.ceil(y1), src.shape[0]))
        self.delete("all")
        if cx1 > cx0 and cy1 > cy0:
            crop = src[cy0:cy1, cx0:cx1]
            dw, dh = max(int(round((cx1 - cx0) * s)), 1), max(int(round((cy1 - cy0) * s)), 1)
            interp = cv2.INTER_AREA if s < 1 else (cv2.INTER_LINEAR if s < 4 else cv2.INTER_NEAREST)
            view = cv2.resize(crop, (dw, dh), interpolation=interp)
            self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(view, cv2.COLOR_BGR2RGB)))
            px, py = (cx0 - x0) * s, (cy0 - y0) * s
            self.create_image(px, py, anchor="nw", image=self._photo)
        self._draw_markers()

    def _draw_markers(self):
        for m in self.markers:
            x, y = self.img_to_canvas(m["xy"])[0]
            r = m.get("r", 7)
            col = m.get("color", "yellow")
            shape = m.get("shape", "circle")
            if shape == "circle":
                self.create_oval(x - r, y - r, x + r, y + r, outline=col, width=2)
            elif shape == "cross":
                self.create_line(x - r, y - r, x + r, y + r, fill=col, width=2)
                self.create_line(x - r, y + r, x + r, y - r, fill=col, width=2)
            elif shape == "plus":
                self.create_line(x - r, y, x + r, y, fill=col, width=2)
                self.create_line(x, y - r, x, y + r, fill=col, width=2)
            if m.get("label"):
                self.create_text(x + r + 2, y - r - 2, text=m["label"], fill=col, anchor="sw",
                                 font=("TkDefaultFont", 9, "bold"))


class TkPairPicker:
    def __init__(self, cam_img, layer, out_path, pairs=None, model=None, z_plane=0.0, horizon=None,
                 refit=None, meta=None):
        self.layer = layer
        # métadonnées du fichier d'origine (image, from_image, transform...) : conservées à la
        # sauvegarde, sinon le regroupement par caméra de `joint` serait perdu
        self.meta = {k: v for k, v in (meta or {}).items() if k not in ("pairs", "horizon")}
        self.refit = refit          # callable(uv, layer_px, horizon) -> (modèle, texte) ou None
        self.horizon = [tuple(map(float, h)) for h in np.asarray(horizon if horizon is not None else [], float).reshape(-1, 2)]
        self.horizon_mode = False
        self.out = out_path
        self.model = model
        self.z_plane = z_plane
        self.pairs = [(tuple(map(float, a)), tuple(map(float, b))) for a, b in zip(*pairs)] if pairs else []
        self.pending = None
        self.pred = None
        self.adjust_mode = False
        self._grab = None
        self._grab_orig = []
        self.adj = dict(tx=0.0, ty=0.0, rot=0.0, scale=1.0)   # transformation en cours
        self._orig = None                                     # points avant ajustement
        self._drag_base = None

        self.root = tk.Tk()
        self.root.title("cam2world — pointage")
        self.root.geometry("1600x850")

        bar = ttk.Frame(self.root)
        bar.pack(side="top", fill="x")
        self.hz_btn = ttk.Button(bar, text="Mode horizon (h)", command=self.toggle_horizon)
        self.hz_btn.pack(side="left", padx=4)
        self.adj_btn = ttk.Button(bar, text="Ajuster en bloc (a)", command=self.toggle_adjust)
        self.adj_btn.pack(side="left", padx=4)
        ttk.Button(bar, text="Tout supprimer", command=self.clear_all).pack(side="left", padx=4)
        self.refit_btn = ttk.Button(bar, text="Recalibrer (r)", command=self.do_refit)
        self.refit_btn.pack(side="left", padx=4)
        if self.refit is None:
            self.refit_btn.state(["disabled"])
        for txt, cmd in (("Annuler (u)", self.undo), ("Ajuster (f)", self.fit_all),
                         ("Sauver (s)", self.save), ("Quitter (q)", self.quit)):
            ttk.Button(bar, text=txt, command=cmd).pack(side="left", padx=4)
        self.status = tk.StringVar()
        ttk.Label(bar, textvariable=self.status).pack(side="left", padx=12)

        body = ttk.Frame(self.root)
        body.pack(side="top", fill="both", expand=True)
        self.cv_cam = ZoomCanvas(body, cam_img, on_left_drag=self._left_cam)
        self.cv_layer = ZoomCanvas(body, layer.img, on_left_drag=self._left_layer)
        self.cv_cam.pack(side="left", fill="both", expand=True, padx=1)
        self.cv_layer.pack(side="left", fill="both", expand=True, padx=1)

        for key, fn in (("u", self.undo), ("s", self.save), ("q", self.quit), ("f", self.fit_all),
                        ("h", self.toggle_horizon), ("a", self.toggle_adjust), ("r", self.do_refit)):
            self.root.bind(f"<KeyPress-{key}>", lambda e, fn=fn: fn() if not self._in_entry(e) else None)
        for key, dx, dy in (("Left", -1, 0), ("Right", 1, 0), ("Up", 0, -1), ("Down", 0, 1)):
            self.root.bind(f"<KeyPress-{key}>",
                           lambda e, dx=dx, dy=dy: self._nudge(dx * (10 if e.state & 1 else 1),
                                                               dy * (10 if e.state & 1 else 1)))
        self.root.bind("<KeyPress-bracketleft>", lambda e: self._rotate(-0.5 if e.state & 1 else -0.05))
        self.root.bind("<KeyPress-bracketright>", lambda e: self._rotate(0.5 if e.state & 1 else 0.05))
        self.root.bind("<KeyPress-minus>", lambda e: self._scale(1 / 1.001))
        self.root.bind("<KeyPress-plus>", lambda e: self._scale(1.001))
        self.root.bind("<KeyPress-equal>", lambda e: self._scale(1.001))
        self.root.bind("<KeyPress-0>", lambda e: self._reset_adjust())
        self.root.protocol("WM_DELETE_WINDOW", self.quit)
        self.refresh()
        self.root.mainloop()

    @staticmethod
    def _in_entry(e):
        return isinstance(e.widget, (tk.Entry, ttk.Entry))

    # ---- actions ----
    def toggle_horizon(self):
        self.horizon_mode = not self.horizon_mode
        self.hz_btn.configure(text="QUITTER mode horizon (h)" if self.horizon_mode else "Mode horizon (h)")
        self.refresh()

    # ---- ajustement en bloc ----
    def toggle_adjust(self):
        self.adjust_mode = not self.adjust_mode
        if self.adjust_mode:
            # on repart toujours des points ACTUELS : les paires ajoutées et les retouches
            # faites depuis le dernier ajustement font partie de la nouvelle base
            self._rebase_adjust()
            self.horizon_mode = False
            self.hz_btn.configure(text="Mode horizon (h)")
        self.adj_btn.configure(text="QUITTER ajustement (a)" if self.adjust_mode else "Ajuster en bloc (a)")
        self.refresh()

    def _rebase_adjust(self):
        """Fige les points actuels comme base de l'ajustement et remet la transformation à zéro."""
        self._orig = ([p[0] for p in self.pairs], list(self.horizon))
        self._center0 = self._center()
        self.adj = dict(tx=0.0, ty=0.0, rot=0.0, scale=1.0)
        self._drag_base = None

    def _center(self):
        pts = np.array([p[0] for p in self.pairs] + list(self.horizon), float).reshape(-1, 2)
        return pts.mean(axis=0) if len(pts) else np.array([self.cv_cam.w / 2, self.cv_cam.h / 2])

    def _apply_adjust(self):
        """Réapplique la transformation courante aux points d'origine."""
        if self._orig is None:
            return
        cams, hz = self._orig
        if len(cams) != len(self.pairs) or len(hz) != len(self.horizon):
            self._rebase_adjust()      # la liste de points a changé : jamais de paire perdue
            self.refresh()
            return
        M = similarity_matrix(self.adj["tx"], self.adj["ty"], self.adj["rot"], self.adj["scale"],
                              center=tuple(self._center0))
        new_cam = apply_transform(M, np.array(cams).reshape(-1, 2)) if cams else np.zeros((0, 2))
        new_hz = apply_transform(M, np.array(hz).reshape(-1, 2)) if hz else np.zeros((0, 2))
        self.pairs = [((float(a), float(b)), p[1]) for (a, b), p in zip(new_cam, self.pairs)]
        self.horizon = [(float(a), float(b)) for a, b in new_hz]
        self.refresh()

    def _ensure_adjust(self):
        if self._orig is None:
            self._rebase_adjust()

    def _nudge(self, dx, dy):
        if not self.adjust_mode:
            return
        self._ensure_adjust()
        self.adj["tx"] += dx; self.adj["ty"] += dy
        self._apply_adjust()

    def _rotate(self, d):
        if not self.adjust_mode:
            return
        self._ensure_adjust()
        self.adj["rot"] += d
        self._apply_adjust()

    def _scale(self, k):
        if not self.adjust_mode:
            return
        self._ensure_adjust()
        self.adj["scale"] *= k
        self._apply_adjust()

    def _reset_adjust(self):
        if self._orig is None:
            return
        self.adj = dict(tx=0.0, ty=0.0, rot=0.0, scale=1.0)
        self._apply_adjust()

    def _on_drag(self, dx, dy, phase):
        self._ensure_adjust()
        if phase == "start":
            self._drag_base = (self.adj["tx"], self.adj["ty"])
        elif phase in ("move", "end") and self._drag_base is not None:
            self.adj["tx"] = self._drag_base[0] + dx
            self.adj["ty"] = self._drag_base[1] + dy
            self._apply_adjust()
            if phase == "end":
                self._drag_base = None

    # ---- clic / glisser sur les deux vues ----
    def _left_cam(self, cv, x, y, dx, dy, phase):
        if self.adjust_mode:
            self._on_drag(dx, dy, phase if phase != "click" else "end")
            return
        if phase == "start":
            pts = self.horizon if self.horizon_mode else [p[0] for p in self.pairs]
            self._grab = ("hz" if self.horizon_mode else "cam", cv.nearest(pts, x, y))
            self._grab_orig = list(pts)
        elif phase in ("move", "end") and self._grab and self._grab[1] is not None:
            kind, i = self._grab
            nx, ny = self._grab_orig[i][0] + dx, self._grab_orig[i][1] + dy
            if kind == "hz":
                self.horizon[i] = (nx, ny)
            else:
                self.pairs[i] = ((nx, ny), self.pairs[i][1])
            self.refresh()
        elif phase == "click":
            if self._grab and self._grab[1] is not None:
                # clic sur un point existant : on ne duplique pas, et on annule le
                # micro-déplacement dû au tremblement de la souris pendant le clic
                kind, i = self._grab
                if kind == "hz":
                    self.horizon[i] = self._grab_orig[i]
                else:
                    self.pairs[i] = (self._grab_orig[i], self.pairs[i][1])
                self.refresh()
                return
            if 0 <= x < cv.w and 0 <= y < cv.h:     # pas de point hors de l'image
                self.click_cam(cv, x, y)

    def _left_layer(self, cv, x, y, dx, dy, phase):
        if phase == "start":
            self._grab = ("layer", cv.nearest([p[1] for p in self.pairs], x, y))
            self._grab_orig = [p[1] for p in self.pairs]
        elif phase in ("move", "end") and self._grab and self._grab[1] is not None:
            i = self._grab[1]
            self.pairs[i] = (self.pairs[i][0], (self._grab_orig[i][0] + dx, self._grab_orig[i][1] + dy))
            self.refresh()
        elif phase == "click":
            if self._grab and self._grab[1] is not None:
                i = self._grab[1]
                self.pairs[i] = (self.pairs[i][0], self._grab_orig[i])
                self.refresh()
                return
            if 0 <= x < cv.w and 0 <= y < cv.h:
                self.click_layer(cv, x, y)

    def do_refit(self):
        """Réestime la pose sur les points actuels et met à jour la prédiction."""
        if self.refit is None or len(self.pairs) < 4:
            self.status.set("Recalibrage : il faut au moins 4 paires" if self.refit else
                            "Recalibrage indisponible (lancez track avec --model)")
            return
        uv = np.array([p[0] for p in self.pairs], float)
        sp = np.array([p[1] for p in self.pairs], float)
        try:
            out = self.refit(uv, sp, np.array(self.horizon, float).reshape(-1, 2))
        except Exception as e:
            self.status.set(f"Recalibrage échoué : {e}")
            return
        if out is None:
            return
        self.model, txt = out
        self.refit_txt = txt
        print(f"[pick] recalibré : {txt}")
        self.refresh()
        self.status.set(f"Recalibré — {txt}")

    def clear_all(self):
        from tkinter import messagebox
        n = len(self.pairs) + len(self.horizon)
        if n and not messagebox.askyesno("Tout supprimer",
                                         f"Supprimer les {len(self.pairs)} paires et "
                                         f"{len(self.horizon)} points d'horizon ?"):
            return
        self.pairs, self.horizon, self.pending, self.pred = [], [], None, None
        self._orig = None
        self.adj = dict(tx=0.0, ty=0.0, rot=0.0, scale=1.0)
        self.refresh()

    def click_cam(self, cv, x, y):
        if self.horizon_mode:
            self.horizon.append((x, y))
            self.refresh()
            return
        self.pending = (x, y)
        self.pred = None
        if self.model is not None:
            P, ok = self.model.image_to_ground(np.array([[x, y]]), self.z_plane)
            if ok[0]:
                px = self.layer.ground_to_pixel(P[:, :2])[0]
                self.pred = (float(px[0]), float(px[1]))
                self.cv_layer.center_on(self.pred, scale=max(self.cv_layer.scale, 2.0))
        self.refresh()

    def click_layer(self, cv, x, y):
        if self.pending is None:
            return
        self.pairs.append((self.pending, (x, y)))
        self.pending = None
        self.pred = None
        if self.adjust_mode:
            self._rebase_adjust()
        self.refresh()

    def undo(self):
        if self.horizon_mode and self.horizon:
            self.horizon.pop()
        elif self.pending is not None:
            self.pending = None
            self.pred = None
        elif self.pairs:
            self.pairs.pop()
            if self.adjust_mode:
                self._rebase_adjust()
        self.refresh()

    def fit_all(self):
        self.cv_cam.fit()
        self.cv_layer.fit()

    def save(self):
        uv = np.array([p[0] for p in self.pairs]).reshape(-1, 2)
        sp = np.array([p[1] for p in self.pairs]).reshape(-1, 2)
        md = dict(self.meta)
        md["layer_image"] = md.get("layer_image") or self.layer.path
        save_pairs(self.out, uv, sp, md, horizon=self.horizon)
        print(f"[pick] {len(self.pairs)} paires, {len(self.horizon)} pts horizon sauvés dans {self.out}")
        self.status.set(f"{len(self.pairs)} paires, {len(self.horizon)} pts horizon — sauvé dans {self.out}")

    def quit(self):
        self.save()
        self.root.destroy()

    # ---- affichage ----
    def refresh(self):
        cam_m, layer_m = [], []
        for i, (pc, ps) in enumerate(self.pairs):
            cam_m.append(dict(xy=pc, label=str(i)))
            layer_m.append(dict(xy=ps, label=str(i)))
        for hz in self.horizon:
            cam_m.append(dict(xy=hz, color="orange", shape="plus", r=8))
        if self.pending is not None:
            cam_m.append(dict(xy=self.pending, color="red", shape="plus", r=12))
        if self.pred is not None:
            layer_m.append(dict(xy=self.pred, color="cyan", shape="cross", r=10, label="prédit"))
        if self.model is not None:
            cam_px = self.layer.ground_to_pixel(self.model.C()[:2])[0]
            layer_m.append(dict(xy=cam_px, color="red", shape="cross", r=9, label="caméra"))
        self.cv_cam.markers, self.cv_layer.markers = cam_m, layer_m
        self.cv_cam.render()
        self.cv_layer.render()
        st = (f"{len(self.pairs)} paires, {len(self.horizon)} pts horizon | molette: zoom, "
              f"clic droit: déplacer la vue, glisser un point: le déplacer | u s q f h a"
              + (" r" if self.refit is not None else ""))
        if getattr(self, "refit_txt", None):
            st += f" | dernier recalibrage : {self.refit_txt}"
        if self.horizon_mode:
            st = "MODE HORIZON : cliquez sur la ligne d'horizon dans l'image caméra | " + st
        if self.adjust_mode:
            a = self.adj
            st = (f"AJUSTEMENT : glisser / flèches / [ ] / - + / 0=annuler — "
                  f"transl. ({a['tx']:+.1f}, {a['ty']:+.1f}) px, rot {a['rot']:+.3f}°, "
                  f"échelle {a['scale']:.5f} | " + st)
        if self.pending is not None:
            st += "  [point caméra en attente → cliquez sur la couche]"
        self.status.set(st)