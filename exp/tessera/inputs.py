"""PASTIS-R patches as Tessera time tokens, per pixel, at several temporal resolutions.

Raw data (data/PASTIS-R, manyup.data.datasets.pastis): S2 (T, 10, 128, 128) int16 reflectance
x 1e4 in B02..B12 order, S1A (T, 3, 128, 128) float16 10 log10(power) dB, own dates per
modality. Restricted to the agri year 2018-10-01..2019-09-30 (AGRI_YEAR, as every PASTIS run).

Conversions to Tessera v2's training inputs (third_party/tessera/model.py constants):
  S2   bands reordered to B04 B02 B03 B08 B8A B05 B06 B07 B11 B12; raw units
  S1   Tessera stores (20 log10(amplitude) + 50) x 200 with amplitude = the RTC power value,
       i.e. (2 dB + 50) x 200 in power dB; VV, VH only (drop VV-VH); S1A statistics
  DOY  raw day of year 1..365; in the Oct..Sep agri year every date has its own DOY
  invalid  S2 pixel-frames at the -10000 nodata value (PASTIS May frames, see the
       pastis_clean task); no cloud mask (a B02 > 0.2 mask did not help in the frozen probe)

Temporal levels (a token is one time step of one modality at one pixel):
  raw    every acquisition, its own DOY
  semi   half-month composites (1st-15th, 16th-end), DOY = the 8th / 23rd
  mon    calendar-month composites, DOY = the 15th
  bimon  2-month composites Oct-Nov, Dec-Jan, Feb-Mar, Apr-May, Jun-Jul, Aug-Sep, DOY = the
         1st of the 2nd month (they do not nest in seasons: pairs bimon > mon / semi / raw)
  sea    3-month composites Oct-Dec, Jan-Mar, Apr-Jun, Jul-Sep (Task.season = 3), DOY =
         the 15th of the middle month
  uniK   K evenly spaced acquisitions per modality (Tessera's own linspace subsample)
Composites: S2 per-pixel median of valid frames, S1 mean (the spec reducers). A window with
no frame for the patch has no token; a pixel with no valid frame in a window has an invalid
token there.
Every token also carries the index of its window at each coarser level (Tokens.index: season
0..3, bimon 0..5, month 0..11, half 0..23; -1 where a composite spans several), so a finer
level's tokens can be matched to the coarse window they refine.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from exp.tessera.model import S1A_MEAN, S1A_STD, S2_MEAN, S2_STD

ROOT = Path(__file__).resolve().parents[2] / "data" / "PASTIS-R"
WINDOW = ("20181001", "20190930")
FOLDS = {"train": (1, 2, 3), "val": (4,), "test": (5,)}
S2_ORDER = [2, 0, 1, 6, 7, 3, 4, 5, 8, 9]          # PASTIS B02..B12 -> Tessera order
MONTHS = [(2018, m) for m in (10, 11, 12)] + [(2019, m) for m in range(1, 10)]
NODATA = -10000


def _doy(y, m, d) -> int:
    return dt.date(y, m, d).timetuple().tm_yday


# the window index of a token at each composite level (-1: the token spans several windows)
WINDOW_KEYS = ("season", "bimon", "month", "half")
LEVEL_KEY = {"sea": "season", "bimon": "bimon", "mon": "month", "semi": "half"}
LEVEL_W = {"sea": 4, "bimon": 6, "mon": 12, "semi": 24}


@dataclass
class Tokens:
    """one modality at one level: x (P, T, C) standardized, doy (T,), valid (P, T), and index
    {season, bimon, month, half} -> (T,) the window each token lies in at that level."""
    x: torch.Tensor
    doy: torch.Tensor
    valid: torch.Tensor
    index: dict

    @property
    def T(self):
        return self.x.shape[1]

    @property
    def month(self):
        return self.index["month"]

    @property
    def season(self):
        return self.index["season"]

    def window(self, level: str) -> torch.Tensor:
        """(T,) index of each token's window at composite level `level` (sea/bimon/mon/semi)."""
        return self.index[LEVEL_KEY[level]]

    def take(self, i):
        return Tokens(self.x[:, i], self.doy[i], self.valid[:, i], {k: v[i] for k, v in self.index.items()})


class Patch:
    """One PASTIS patch on a device; levels are built lazily."""

    def __init__(self, s2, s2_dates, s1, s1_dates, target, device):
        self.device = device
        # S2 (T, 10, H, W) -> (P, T, 10) Tessera order, raw units; nodata mask
        s2 = torch.as_tensor(s2, device=device).float()
        T2, _, H, W = s2.shape
        self.hw = (H, W)
        s2 = s2[:, S2_ORDER].reshape(T2, 10, H * W).permute(2, 0, 1)
        self.s2_valid = ~(s2 <= NODATA + 1).all(-1)
        s1 = torch.as_tensor(s1, device=device).float()[:, :2]
        T1 = s1.shape[0]
        s1 = (2 * s1.reshape(T1, 2, H * W).permute(2, 0, 1) + 50) * 200
        self.s1_valid = torch.isfinite(s1).all(-1)
        self.s2, self.s1 = s2, torch.nan_to_num(s1)
        self.d2, self.d1 = s2_dates, s1_dates
        self.target = target

    # -- raw and windows ------------------------------------------------------------------
    @staticmethod
    def _date_idx(dates):
        mon = np.array([MONTHS.index((d.year, d.month)) for d in dates])
        return mon, mon // 3

    @staticmethod
    def _date_index(dates) -> dict:
        mon = np.array([MONTHS.index((d.year, d.month)) for d in dates])
        half = 2 * mon + (np.array([d.day for d in dates]) > 15)
        return {"season": mon // 3, "bimon": mon // 2, "month": mon, "half": half}

    def _std(self, mod, x):
        mean, std = (S2_MEAN, S2_STD) if mod == "S2" else (S1A_MEAN, S1A_STD)
        return (x - torch.as_tensor(mean, device=x.device)) / torch.as_tensor(std + 1e-9, device=x.device)

    def _raw(self, mod) -> Tokens:
        x, v, dates = (self.s2, self.s2_valid, self.d2) if mod == "S2" else (self.s1, self.s1_valid, self.d1)
        doy = [_doy(d.year, d.month, d.day) for d in dates]
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.device)
        return Tokens(self._std(mod, x), t(doy).float(), v,
                      {k: t(a) for k, a in self._date_index(dates).items()})

    def _composite(self, mod, groups) -> Tokens:
        """groups: [(frame indices, doy, {window key: index})] -> one token per non-empty group."""
        x, v = (self.s2, self.s2_valid) if mod == "S2" else (self.s1, self.s1_valid)
        xs, vs, doys, inds = [], [], [], []
        for idx, doy, ind in groups:
            if len(idx) == 0:
                continue
            g = x[:, idx]
            gv = v[:, idx]
            if mod == "S2":
                c = torch.where(gv[..., None], g, torch.nan).nanmedian(1).values
            else:
                c = (g * gv[..., None]).sum(1) / gv.sum(1, keepdim=True).clamp(min=1)
            xs.append(torch.nan_to_num(c)); vs.append(gv.any(1))
            doys.append(doy); inds.append(ind)
        t = lambda a: torch.as_tensor(np.asarray(a), device=self.device)
        return Tokens(self._std(mod, torch.stack(xs, 1)), t(doys).float(), torch.stack(vs, 1),
                      {k: t([d.get(k, -1) for d in inds]) for k in WINDOW_KEYS})

    def level(self, name: str, mod: str) -> Tokens:
        key = (name, mod)
        cache = self.__dict__.setdefault("_levels", {})
        if key in cache:
            return cache[key]
        dates = self.d2 if mod == "S2" else self.d1
        mon, _ = self._date_idx(dates)
        day = np.array([d.day for d in dates])
        if name == "raw":
            tok = self._raw(mod)
        elif name.startswith("uni"):
            k = int(name[3:])
            r = self._raw(mod)
            tok = r.take(torch.as_tensor(np.linspace(0, r.T - 1, min(k, r.T)).astype(int), device=self.device))
        elif name == "mon":
            tok = self._composite(mod, [(np.where(mon == j)[0], _doy(*MONTHS[j], 15),
                                         {"month": j, "season": j // 3, "bimon": j // 2}) for j in range(12)])
        elif name == "semi":
            g = []
            for j in range(12):
                for half, (lo, hi, dd) in enumerate(((1, 15, 8), (16, 31, 23))):
                    g.append((np.where((mon == j) & (day >= lo) & (day <= hi))[0], _doy(*MONTHS[j], dd),
                              {"half": 2 * j + half, "month": j, "season": j // 3, "bimon": j // 2}))
            tok = self._composite(mod, g)
        elif name == "bimon":       # Oct-Nov, Dec-Jan, ..., Aug-Sep; DOY = the 1st of the 2nd month
            tok = self._composite(mod, [(np.where(mon // 2 == b)[0], _doy(*MONTHS[2 * b + 1], 1),
                                         {"bimon": b}) for b in range(6)])
        elif name == "sea":
            tok = self._composite(mod, [(np.where(mon // 3 == s)[0], _doy(*MONTHS[3 * s + 1], 15),
                                         {"season": s}) for s in range(4)])
        else:
            raise ValueError(name)
        cache[key] = tok
        return tok


class PastisPatches(torch.utils.data.Dataset):
    """split -> raw numpy arrays of each patch (CPU, for a DataLoader); Patch(...) on GPU."""

    def __init__(self, split: str, root: Path = ROOT, limit: int | None = None):
        feats = json.load(open(root / "metadata.geojson"))["features"]
        # benchmark folds, enumerated fold by fold in metadata order (as PastisDataset)
        props = [f["properties"] for f in feats]
        self.items = [p for fold in FOLDS[split] for p in props if p["Fold"] == fold]
        if limit:
            self.items = self.items[:limit]
        self.root = root

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p = self.items[i]
        pid = p["ID_PATCH"]
        out = {"id": int(pid)}
        for m in ("S2", "S1A"):
            dd = [str(v) for _, v in sorted(p[f"dates-{m}"].items(), key=lambda x: int(x[0]))]
            keep = [j for j, d in enumerate(dd) if WINDOW[0] <= d <= WINDOW[1]]
            x = np.load(self.root / f"DATA_{m}" / f"{m}_{pid}.npy", mmap_mode="r")
            out[m] = np.ascontiguousarray(x[keep]).astype(np.float32)
            out[m + "_dates"] = [dt.date(int(dd[j][:4]), int(dd[j][4:6]), int(dd[j][6:])) for j in keep]
        out["target"] = np.load(self.root / "ANNOTATIONS" / f"TARGET_{pid}.npy")[0].astype(np.int64)
        return out


def to_patch(item, device) -> Patch:
    return Patch(item["S2"], item["S2_dates"], item["S1A"], item["S1A_dates"], item["target"], device)
