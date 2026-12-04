"""Fenêtres temporelles de validité d'une pose.

Un fichier de mouvements (CSV `aoi,yyyymmdd,hhmm`) liste les instants où chaque caméra a bougé.
Entre deux mouvements consécutifs la pose est constante : une image prise dans `[t_i, t_i+1[`
vaut donc pour tout cet intervalle, et c'est cette fenêtre qu'on attache au modèle calibré.

Les noms d'images suivent `...YYYY-MMDD_AOI_HHMMSS...` (ex. `4int_iv00_2025-0430_4int_120008.jpg`).
"""
from __future__ import annotations

import csv
import os
import re
from datetime import datetime

NAME_RE = re.compile(r"(?P<y>\d{4})-(?P<m>\d{2})(?P<d>\d{2})_(?P<aoi>[A-Za-z0-9]+)_"
                     r"(?P<H>\d{2})(?P<M>\d{2})(?P<S>\d{2})")


def parse_name(path):
    """(aoi, datetime) depuis un nom de fichier, ou (None, None)."""
    m = NAME_RE.search(os.path.basename(str(path)))
    if not m:
        return None, None
    g = m.groupdict()
    return g["aoi"], datetime(int(g["y"]), int(g["m"]), int(g["d"]),
                              int(g["H"]), int(g["M"]), int(g["S"]))


def read_moves(path):
    """{aoi: [datetime trié]} depuis un CSV aoi,yyyymmdd,hhmm."""
    moves = {}
    with open(path, newline="") as fh:
        for row in csv.reader(fh):
            row = [c.strip() for c in row if c.strip()]
            if len(row) < 3 or not row[1].isdigit():
                continue
            moves.setdefault(row[0], []).append(
                datetime.strptime(row[1] + row[2].zfill(4), "%Y%m%d%H%M"))
    for k in moves:
        moves[k] = sorted(set(moves[k]))
    return moves


def window_for(moves, aoi, dt):
    """(début, fin, indice) de l'intervalle contenant `dt`. None = borne ouverte."""
    ts = moves.get(aoi)
    if not ts or dt is None:
        return None, None, None
    if dt < ts[0]:
        return None, ts[0], -1                     # avant le premier mouvement connu
    for i in range(len(ts) - 1):
        if ts[i] <= dt < ts[i + 1]:
            return ts[i], ts[i + 1], i
    return ts[-1], None, len(ts) - 1               # après le dernier mouvement


FMT = "%Y%m%d_%H%M%S"


def fmt(dt):
    """Horodatage compact yyyymmdd_hhmmss (None si absent)."""
    return None if dt is None else dt.strftime(FMT)


def parse(txt):
    """Inverse de fmt()."""
    return None if not txt else datetime.strptime(txt, FMT)


iso = fmt  # compatibilité