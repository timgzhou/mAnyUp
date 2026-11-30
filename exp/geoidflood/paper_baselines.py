"""GEOID-Flood paper baselines (arXiv:2608.02315, Table 3) on OUR flood-tracking tiles, for the comparison with
MiSTR (2026-11-21, memory geoid-paper-baselines). Runs in the paper's own environment
(/scratch/timz/ext/geoid-flood/.venv: terratorch 1.1 + geoid_flood): the model, optimizer, LR schedule and
loss are THEIR config's (configs/fusion/<cfg>.yaml -> geoid_flood FloodSegmentationTask), unchanged except
S1 GRD -> S1 RTC (TerraMind's native sen1rtc modality; our series and MiSTR are Planetary Computer RTC).

Data = the 512-px same-scene quadrants (data/GEOID-Flood-tiles512-samescene, the tiles MiSTR trains / tests on):
  post   = the PC RTC copy of GEOID's post scene (data/GEOID-Flood-tileseries-long2/cache, the series' post pass)
  pre    = pre=curated: PC RTC copy of GEOID's CEMS pre-event scene (data/GEOID-Flood-prescene-rtc)
           pre=rule   : the same-orbit series pass nearest 30 d before the post (deployable, no analyst choice)
  s2     = GEOID's pre-event S2 L2A composite (3-week window before the event; same in both settings)
  label  = GEOID 3-class label (255 ignored)
Training follows their recipe: random 256-px crops, D4, batch 32 (16 with S2), <= 20 epochs, early stopping
(patience 5) on val flood IoU over non-overlapping 256-px windows, best-val weights kept. SUBSAMPLED: each
epoch draws `crops` random crops per training quadrant (default 4; their stride-128 inventory is ~9 per
512 px of a 1024 tile). Test predictions (512 px, 4 non-overlapping windows as their tiled test) are saved
for scoring with the flood-tracking metrics (exp.geoidflood.score_baselines).

    python exp/geoidflood/paper_baselines.py cfg=early_s1 pre=curated [seed=0 crops=4 max_min=165]
      cfg in early_s1, mid_s1, early_s2pre, early_s1s2pre, mid_s1s2pre
      -> results/geoidflood_baselines/<name>/{pred_test.npz, row.json}, checkpoints/geoidflood_baselines/<name>.pt
"""
import copy
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml
from rasterio.windows import Window

REPO = Path("/scratch/timz/ext/geoid-flood")
TILES = Path("data/GEOID-Flood-tiles512-samescene")
LONG = Path("data/GEOID-Flood-tileseries-long2/cache")
PRE = Path("data/GEOID-Flood-prescene-rtc")
S2ROOT = Path("data/GEOID-Flood-full/geoid-flood")
OUT, CK = Path("results/geoidflood_baselines"), Path("checkpoints/geoidflood_baselines")
CFG = {"early_s1": "early_s1_finetune", "mid_s1": "mid_s1_finetune", "early_s2pre": "early_s2pre_s1post_finetune",
       "early_s1s2pre": "early_s1s2pre_s1post_finetune", "mid_s1s2pre": "mid_s1s2pre_s1post_finetune"}
S2_IDX = [1, 2, 3, 4, 5, 6, 7, 8, 10, 11]           # their S2L2A_BAND_SELECT_INDICES (B02..B08, B8A, B11, B12)
NODATA, IGN, CROP = -32768, 255, 256


def swap_rtc(o):
    """Recursively rename the sen1grd modality to sen1rtc in a model_args tree."""
    if isinstance(o, dict):
        return {("sen1rtc" if k == "sen1grd" else k): swap_rtc(v) for k, v in o.items()}
    if isinstance(o, list):
        return [swap_rtc(v) for v in o]
    return "sen1rtc" if o == "sen1grd" else o


class Data:
    """One split's quadrants with every input the config needs; layout per sample = their fused channel order:
    [S2_pre (10) if s2] [S1_pre (2) if s1pre] [S1_post (2)], standardized with their means / stds."""

    def __init__(self, split, pre, s2, s1pre, stats):
        self.pre, self.s2, self.s1pre, self.st = pre, s2, s1pre, stats
        tiles = json.load(open(TILES / f"{split}.json"))
        self.Y = np.load(TILES / f"{split}.y.npy", mmap_mode="r")
        lrec = {(r["key"], r["quad"]): r for r in json.load(open(LONG / f"{split}.json"))}
        self.X = np.memmap(LONG / f"{split}.x", dtype=np.int16, mode="r").reshape(-1, 2, 512, 512)
        self.recs, miss = [], {"post": 0, "pre": 0, "s2": 0}
        self._pre = {}
        for i, t in enumerate(tiles):
            lr = lrec.get((t["key"], t["quad"]))
            if lr is None:
                miss["post"] += 1
                continue
            r = dict(i=i, key=t["key"], quad=t["quad"], row=t["row"], col=t["col"], post=lr["off"] + lr["post"])
            if s1pre:
                if pre == "rule":
                    tt = [dt.datetime.fromisoformat(x) for x in lr["time"]]
                    tgt = tt[lr["post"]] - dt.timedelta(days=30)
                    cand = list(range(lr["post"]))
                    if not cand:
                        miss["pre"] += 1
                        continue
                    j = min(cand, key=lambda q: abs(tt[q] - tgt))
                    r["pre"], r["pre_gap"] = lr["off"] + j, (tt[lr["post"]] - tt[j]).days
                else:
                    p = PRE / t["key"].rsplit("-", 1)[0] / f"{t['key']}.npz"
                    if not p.exists():
                        miss["pre"] += 1
                        continue
                    r["pre_file"] = str(p)
            if s2:
                f = sorted((S2ROOT / t["key"].rsplit("-", 1)[0] / "s2l2a").glob(f"{t['key']}_s2l2a_pre_*.tif"))
                if not f:
                    miss["s2"] += 1
                    continue
                r["s2"] = str(f[0])
            self.recs.append(r)
        print(f"{split}: {len(self.recs)} / {len(tiles)} quadrants (missing {miss})", flush=True)

    def _s1(self, a):                                            # (2, H, W) centi-dB int16 -> standardized
        x = a.astype(np.float32) / 100
        bad = a == NODATA
        x = (x - self.st["s1_mean"][:, None, None]) / self.st["s1_std"][:, None, None]
        x[bad] = 0.0
        return x

    def load(self, k):
        r = self.recs[k]
        ch = []
        if self.s2:
            with rasterio.open(r["s2"]) as g:
                s = g.read([b + 1 for b in S2_IDX], window=Window(r["col"], r["row"], 512, 512),
                           boundless=True, fill_value=0).astype(np.float32)
            bad = s == 0
            s = (s - self.st["s2_mean"][:, None, None]) / self.st["s2_std"][:, None, None]
            s[bad] = 0.0
            ch.append(s)
        if self.s1pre:
            if self.pre == "rule":
                ch.append(self._s1(np.asarray(self.X[r["pre"]])))
            else:
                z = self._pre.get(r["pre_file"])
                if z is None:
                    z = np.load(r["pre_file"])
                    z = self._pre.setdefault(r["pre_file"], (list(z["quads"]), z["data"]))
                ch.append(self._s1(z[1][:, z[0].index(r["quad"])]))
        ch.append(self._s1(np.asarray(self.X[r["post"]])))
        return np.concatenate(ch, 0), np.asarray(self.Y[r["i"]]).astype(np.int64)


def d4(x, y, rng):
    k = int(rng.integers(4))
    x, y = np.rot90(x, k, (1, 2)), np.rot90(y, k, (0, 1))
    if rng.random() < 0.5:
        x, y = x[:, :, ::-1], y[:, ::-1]
    return np.ascontiguousarray(x), np.ascontiguousarray(y)


def windows(x):                                                   # (C, 512, 512) -> 4 non-overlapping 256 crops
    return [x[..., r:r + CROP, c:c + CROP] for r in (0, CROP) for c in (0, CROP)]


@torch.no_grad()
def predict(model, data, bs=16):
    """-> (N, 512, 512) uint8 argmax per quadrant (their tiled test: non-overlapping 256-px windows)."""
    model.eval()
    out = np.zeros((len(data.recs), 512, 512), np.uint8)
    for k in range(len(data.recs)):
        x, _ = data.load(k)
        xb = torch.from_numpy(np.stack(windows(x))).cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = model(xb).output.argmax(1).cpu().numpy().astype(np.uint8)
        out[k, :CROP, :CROP], out[k, :CROP, CROP:], out[k, CROP:, :CROP], out[k, CROP:, CROP:] = p
    return out


def flood_iou(pred, data):
    tp = fp = fn = 0
    for k in range(len(data.recs)):
        y = np.asarray(data.Y[data.recs[k]["i"]])
        ok = y != IGN
        pf, yf = (pred[k] == 2) & ok, (y == 2) & ok
        tp, fp, fn = tp + int((pf & yf).sum()), fp + int((pf & ~yf).sum()), fn + int((~pf & yf).sum())
    return tp / max(tp + fp + fn, 1)


def main(a):
    kw = dict(x.split("=", 1) for x in a)
    cfg, pre, seed = kw["cfg"], kw.get("pre", "curated"), int(kw.get("seed", 0))
    crops, max_min = int(kw.get("crops", 4)), float(kw.get("max_min", 165))
    y = yaml.safe_load(open(REPO / "configs/fusion" / f"{CFG[cfg]}.yaml"))
    d = y["data"]["init_args"]
    mods_pre = d.get("modalities_pre", d.get("modalities", ["s1grd"]))
    s2, s1pre = "s2l2a" in mods_pre, "s1grd" in mods_pre
    name = f"gfb_{cfg}" + (f"_{pre}" if s1pre else "") + f"_s{seed}"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # S1 RTC dB stats from the training posts (their config's are GRD dB); S2 = their config's
    st = {"s2_mean": np.array([d["means"][b] for b in list(d["means"])[:10]], np.float32),
          "s2_std": np.array([d["stds"][b] for b in list(d["stds"])[:10]], np.float32)}
    tr0 = Data("train", pre, False, False, {"s1_mean": np.zeros(2, np.float32), "s1_std": np.ones(2, np.float32)})
    smp = np.stack([np.asarray(tr0.X[tr0.recs[k]["post"]][:, ::8, ::8]) for k in rng.choice(len(tr0.recs), 300)])
    v = smp.astype(np.float32).transpose(1, 0, 2, 3).reshape(2, -1)
    v = [b[b > NODATA + 1] / 100 for b in v.astype(np.float32) * 1]
    st["s1_mean"] = np.array([b.mean() for b in v], np.float32)
    st["s1_std"] = np.array([b.std() for b in v], np.float32)
    print("RTC dB stats", st["s1_mean"], st["s1_std"], flush=True)
    tr, va, te = (Data(sp, pre, s2, s1pre, st) for sp in ("train", "val", "test"))
    if kw.get("n"):                                            # smoke test: first n quadrants per split
        for dd in (tr, va, te):
            dd.recs = dd.recs[:int(kw["n"])]
        name += "_smoke"

    sys.path.insert(0, str(REPO / "src"))
    import geoid_flood.models  # noqa: F401  (registers the fusion factories / backbones)
    from geoid_flood.tasks.flood_segmentation import FloodSegmentationTask
    ia = copy.deepcopy(y["model"]["init_args"])

    def num(o):                                   # yaml.safe_load leaves "1e-6" (no dot) a string; their CLI types it
        if isinstance(o, dict):
            return {k: num(v) for k, v in o.items()}
        if isinstance(o, str):
            try:
                return float(o) if any(c in o for c in "e.") and o.replace("e", "").replace("-", "").replace(".", "").replace("+", "").isdigit() else o
            except ValueError:
                return o
        return o
    for k in ("scheduler_hparams", "optimizer_hparams", "lr_overrides"):
        if k in ia:
            ia[k] = num(ia[k])
    ia["lr"] = float(ia["lr"])
    ia["model_args"] = swap_rtc(ia["model_args"])
    for k in ("plot_on_val", "tiled_inference_on_validation", "tiled_inference_on_testing"):
        ia[k] = False
    task = FloodSegmentationTask(**ia)
    model = task.model.cuda()
    oc = task.configure_optimizers()
    opt = oc["optimizer"] if isinstance(oc, dict) else (oc[0][0] if isinstance(oc, tuple) else oc)
    sch = oc.get("lr_scheduler") if isinstance(oc, dict) else (oc[1][0] if isinstance(oc, tuple) else None)
    sch = sch["scheduler"] if isinstance(sch, dict) else sch
    crit = torch.nn.CrossEntropyLoss(ignore_index=IGN)
    bs = y["data"]["init_args"]["batch_size"]
    epochs = int(kw.get("epochs", y["trainer"]["max_epochs"]))
    patience = next(c["init_args"]["patience"] for c in y["trainer"]["callbacks"] if "EarlyStopping" in c["class_path"])
    print(f"{name}: cfg {CFG[cfg]} bs {bs} epochs {epochs} patience {patience} crops/quadrant/epoch {crops}",
          flush=True)

    os.makedirs(CK, exist_ok=True)
    stp = CK / f"{name}.state"
    e0, best, curve, bad_ep = 0, (-1.0, 0, None), [], 0
    if stp.exists():
        s = torch.load(stp, map_location="cuda", weights_only=False)
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"])
        if sch is not None and s.get("sch"):
            sch.load_state_dict(s["sch"])
        e0, best, curve, bad_ep = s["epoch"], s["best"], s["curve"], s["bad"]
        rng = s["rng"]
        print(f"resumed after epoch {e0}", flush=True)
    t0 = time.time()
    for e in range(e0, epochs):
        if bad_ep >= patience:
            break
        if (time.time() - t0) / 60 > max_min:
            print("max_min reached", flush=True)
            sys.exit(3)
        model.train()
        order = rng.permutation(np.repeat(np.arange(len(tr.recs)), crops))
        ls, nb = 0.0, 0
        for b0 in range(0, len(order) - bs + 1, bs):
            xs, ys = [], []
            for k in order[b0:b0 + bs]:
                x, yy = tr.load(k)
                r0, c0 = rng.integers(0, 512 - CROP + 1, 2)
                x, yy = d4(x[:, r0:r0 + CROP, c0:c0 + CROP], yy[r0:r0 + CROP, c0:c0 + CROP], rng)
                xs.append(x), ys.append(yy)
            xb, yb = torch.from_numpy(np.stack(xs)).cuda(), torch.from_numpy(np.stack(ys)).cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = crit(model(xb).output.float(), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            ls, nb = ls + float(loss), nb + 1
        if sch is not None:
            sch.step()
        vi = flood_iou(predict(model, va), va)
        curve.append([e + 1, round(ls / max(nb, 1), 4), round(vi, 4)])
        if vi > best[0]:
            best, bad_ep = (vi, e + 1, {k: v.detach().clone() for k, v in model.state_dict().items()}), 0
        else:
            bad_ep += 1
        print(f"[{name}] epoch {e + 1}/{epochs} loss {ls / max(nb, 1):.4f} val flood IoU {vi:.4f} "
              f"{time.time() - t0:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sch": sch.state_dict() if sch else None,
                    "epoch": e + 1, "best": best, "curve": curve, "bad": bad_ep, "rng": rng}, str(stp) + ".tmp")
        os.replace(str(stp) + ".tmp", stp)
    model.load_state_dict(best[2])
    torch.save(best[2], CK / f"{name}.pt")
    pred = predict(model, te)
    od = OUT / name
    os.makedirs(od, exist_ok=True)
    np.savez_compressed(od / "pred_test.npz", pred=pred, key=np.array([r["key"] for r in te.recs]),
                        quad=np.array([r["quad"] for r in te.recs]),
                        pre_gap=np.array([r.get("pre_gap", -1) for r in te.recs]))
    row = dict(name=name, cfg=CFG[cfg], pre=pre if s1pre else "none", s2=s2, s1pre=s1pre, seed=seed, crops=crops,
               best_epoch=best[1], val_flood_iou=round(best[0], 4), curve=curve, test_flood_iou=round(
                   flood_iou(pred, te), 4), n_test=len(te.recs), rtc_stats={k: v.tolist() for k, v in st.items()})
    json.dump(row, open(od / "row.json", "w"))
    print(json.dumps({k: v for k, v in row.items() if k != "curve"}), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
