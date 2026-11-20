"""A run's configuration: plain dataclasses composed into one RunConfig, saved as JSON next to
the checkpoint. RunConfig.check raises on a composition that cannot run, before training.

    cfg = RunConfig(task="pastis", model=ModelConfig(coarse_patch=16, window_px=8),
                    select=SelectConfig(percentage=0.25),
                    train=TrainConfig(epochs=100, warmup="oracle", warmup_epochs=50,
                                      warmup_windows=8))
    cfg.name()   # mistr_pastis_S16Tsea+S8Tmon_q25_woracle50_seed0_<hash>

Three kinds of run: MiSTR (the default), a fixed-resolution model (fixed=True: coarse tokens
only, S<p>T<sea|mon>), a published baseline (baseline=BaselineConfig(...)).

Run names: a readable tag + a hash of every field set away from its default (not the
NOT_HASHED bookkeeping fields), so adding a field with a default never renames a run. The
configs before the 2026-11-13 rename are read with manyup.mistr.legacy_config and converted by
from_legacy.
"""
import hashlib
import json
from dataclasses import asdict, dataclass, field, fields, replace

ATTENTION = ("one_way", "fine_reads_coarse", "joint")
# the encoder's names for them (manyup.mistr.encoder.OneWayEncoder attn)
ENCODER_ATTN = {"one_way": "cross_hr", "fine_reads_coarse": "cross", "joint": "joint"}
WHERE = ("uncertainty", "random", "grid", "oracle")
WHEN = ("attention", "entropy", "oracle", "random", "all", "attention2", "disagree", "anchor",
        "jattn", "jent", "jpair")
WARMUP = ("none", "oracle", "random", "select")


@dataclass
class ModelConfig:
    backbone: str = "tiny"          # an OlmoEarth size (tiny, base, ...), prithvi_tiny / _100m, terramind_tiny[_joint]
    coarse_patch: int = 16          # S of the coarse tokens: 16, 14, 12, 10, 8, 6, 4 or 2 px
    coarse_time: str = "season"     # T of the coarse tokens: season composites | month (fixed
    #                                 monthly models: every month its own token)
    window_px: int = 8              # the selected windows' size; their fine tokens' S
    crop_time: str = "month"        # T of the fine tokens: month (cut from the monthly images) |
    #                                 season (cut from the coarse step's composite: space-only,
    #                                 one crop per (window, season))
    fine_patch: int = 0             # > 0: a window is tokenized as its sub-patches of this size
    #                                 (e.g. 14 px windows as 7 px tokens: S14Tsea+S7Tmon)
    attention: str = "one_way"      # one_way: fine tokens read the coarse ones and each other,
    #                                 coarse tokens never read fine ones (the coarse pass is
    #                                 reused); fine_reads_coarse: fine tokens read only the coarse
    #                                 ones; joint: one sequence of both
    coarse_head: bool = True        # the head writes a coarse_patch map per token (False: 16 x 16
    #                                 then pooled, the legacy fixed models' head)
    months_prior: bool = False      # the decoder's log(present months) prior (legacy models)
    type_embedding: bool = False    # a learned embedding marking fine tokens (legacy models)


@dataclass
class SelectConfig:
    """The window selector (manyup.mistr.selection.WindowSelector)."""
    where: str = "uncertainty"      # uncertainty | random | grid | oracle
    when: str = "attention"         # attention | entropy | oracle | random | all | attention2 |
                                    # disagree | anchor (two steps per window) | jattn | jent | jpair
                                    # (joint (window, step) threshold): selection.py
    percentage: float = 0.25        # q: the share of windows selected (where uncertainty: of the
    #                                 training distribution, one global threshold; else per sample)
    extra_steps: float = 0.0        # + that many extra (window, coarse step) pairs per selected
    #                                 window on average: the next step of the most uncertain ones
    # training draws percentage / extra_steps per batch from these comma lists ("" = off): one
    # model for several budgets
    percentage_choices: str = ""
    extra_steps_choices: str = ""
    # which step an extra pair adds to a picked window: the next most attended (attention) or the
    # one whose own coarse map disagrees most with the top step's (disagree: the anchor pick)
    extra_pick: str = "attention"
    # where uncertainty: never pick a window with < half of its pixels holding S2 input (raw 0 in
    # every band in every valid month: YieldSAT outside the field polygon / tile padding); those
    # windows rank below every other in the threshold, so the budget moves to windows with data
    input_mask: bool = False


@dataclass
class BaselineConfig:
    """A published method to compare with, in place of the selector (manyup.mistr.baselines).
    Its tokens: model.coarse_patch at `tokens`; APT: coarse patches split to model.window_px."""
    method: str = "upsample"    # upsample | tldr | apt
    tokens: str = "seasons"     # seasons | months: what one token sequence step is
    upsampler: str = "anyup"    # upsample: bilinear | anyup | upa
    space: str = "features"     # upsample: features | predictions (the fixed model's probabilities
    #                             on the token grid; bilinear, upa; training-free)
    r: str = "0.25,0.085,0.043"     # tldr: tokens merged per block, shares of the input tokens
    keep: float = 0.5           # apt: share of coarse cells kept coarse (results/<task>/apt.json)
    scorer: str = "entropy"     # apt: entropy | laplacian (upstream's two patch scorers)
    out_px: int = 1             # upsample features: the output cell side in px. 1: per pixel (both
    #                             papers); o > 1: upsampled to a (P/o)^2 grid, a head writes o x o px
    #                             per cell (MiSTR-like; init = the fixed head's map pooled to o x o)


@dataclass
class TrainConfig:
    epochs: int = 100
    lr: float = 1e-3
    batch_size: int | None = None      # None: the task's batch size
    seed: int = 0
    init_from: str = ""                # checkpoints/<name>.pt to start from (warm start)
    # init_mix: a second checkpoint blended into init_from's weights, every tensor whose shape
    # matches: (1 - w) init_from + w init_mix (w = init_mix_weight); tensors of another shape
    # (the head of a fixed model at another patch size) stay init_from's. w 0.5: a model soup
    # of fixed S<c>Tsea + S<f>Tmon; w 1: the S<f>Tmon backbone under the S<c>Tsea head
    init_mix: str = ""
    init_mix_weight: float = 0.5
    # MiSTR stage 2 (after the warm-up, or every epoch of a warm start): + coarse_loss x the
    # task loss of the coarse tokens' prediction alone (every pixel) + fine_loss x that of the
    # crops' alone (the readout without season tokens, the pixels the crops cover)
    coarse_loss: float = 0.0
    fine_loss: float = 0.0
    # fixed runs: each training batch is, with probability mixres_share, run at S<mixres_patch>
    # Tmon (monthly tokens) instead of the run's own S<c>Tsea, the same weights (head at c px,
    # area-pooled for the finer tokens, as MiSTR reads its crops); val / best epoch = the mean
    # of the two primaries; checkpoint = the S<c>Tsea model (MiSTR init_from)
    mixres_patch: int = 0
    mixres_share: float = 0.5
    # warm-up: the first warmup_epochs train with warmup_windows windows of each sample picked by
    # the label oracle (or at random), every present month, attention warmup_attention; then the
    # selector, the optimizer restarted (backbone at lr x 0.1), the best val epoch from after
    warmup: str = "none"               # none | oracle | random | select
    # (select, 2026-11-15: the run's own selector with where = label oracle, at select.percentage,
    # when as configured (attention: one season), attention warmup_attention; warmup_windows 0)
    warmup_epochs: int = 0
    warmup_windows: int = 0
    warmup_attention: str = "joint"
    head_only: bool = False            # backbone frozen (a linear probe: upsampler baselines)
    # freeze_blocks (2026-11-15): the transformer blocks' attention + MLP weights stay as loaded;
    # embedders, LayerNorms, projection, head and decoder attention train (tag _fzb)
    freeze_blocks: bool = False
    # tune_last (2026-11-15): only the last N transformer blocks + the final norm of the backbone
    # train (embedders and earlier blocks stay as loaded; backward stops at block n - N); 0 = all
    tune_last: int = 0
    freeze_model: bool = False         # the model stays as loaded (training-free baselines)
    compute_split: str = "val"         # the split GMACs are traced on
    eval_percentages: str = ""         # after training, also test at each "q:extra" of this
    #                                    comma list (thresholds refit on val), one row each;
    #                                    q = the run's own percentage ("q:0.5,q:1")
    gpu_data: bool = True              # composite on the GPU (manyup.mistr.data)
    num_workers: int = 8
    max_hours: float | None = None     # stop before an epoch that would end past this; resume
    limit_batches: int = 0             # smoke test: a few batches, nothing written to results
    compute_batches: int = 4           # batches the reported GMACs/sample are traced on


NOT_HASHED = {"train.num_workers", "train.max_hours", "train.limit_batches",
              "train.compute_batches", "train.compute_split", "train.eval_percentages",
              "train.gpu_data"}


@dataclass
class RunConfig:
    task: str = "pastis"
    model: ModelConfig = field(default_factory=ModelConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    fixed: bool = False                        # a fixed-resolution model: coarse tokens only
    baseline: BaselineConfig | None = None     # a published baseline instead of MiSTR

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def fine_patch(self) -> int:
        return self.model.fine_patch or self.model.window_px

    def name(self) -> str:
        """A readable tag + a hash of every field off its default (see the module docstring)."""
        d = _off_default(self.to_dict(), asdict(RunConfig()))
        if self.baseline is not None:
            d["baseline"] = _off_default(asdict(self.baseline), asdict(BaselineConfig()))
        h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
        m, s, t = self.model, self.select, self.train
        T = {"season": "sea", "month": "mon"}[m.coarse_time]
        coarse = f"S{m.coarse_patch}T{T}"
        if self.fixed:
            tag = f"fixed_{self.task}_{coarse}" + (
                f"+S{t.mixres_patch}Tmon-mix{t.mixres_share:g}" if t.mixres_patch else "")
        elif self.baseline is not None:
            b = self.baseline
            tag = (f"{b.method}_{self.task}_S{m.coarse_patch}T{b.tokens[:3]}"
                   + {"upsample": f"-{b.upsampler}" + ("-pred" if b.space == "predictions" else "")
                      + (f"-o{b.out_px}" if b.out_px != 1 else "")
                      + ("-lp" if t.head_only else ""),
                      "tldr": f"-r{b.r}" + ("-ft" if t.epochs else ""),
                      "apt": f"-w{m.window_px}-keep{b.keep:g}"
                             + ("" if b.scorer == "entropy" else f"-{b.scorer}")}[b.method])
        else:
            tag = (f"mistr_{self.task}_{coarse}+S{self.fine_patch}T{m.crop_time[:3]}"
                   + (f"-w{m.window_px}" if m.fine_patch else "")
                   + f"_q{100 * s.percentage:g}"
                   + (f"_x{s.extra_steps:g}" if s.extra_steps else "")
                   + (f"_qset{s.percentage_choices.replace(',', '-')}" if s.percentage_choices else "")
                   + (f"_xset{s.extra_steps_choices.replace(',', '-')}" if s.extra_steps_choices else "")
                   + ("_xdis" if s.extra_pick == "disagree" else "")
                   + (f"_where-{s.where}" if s.where != "uncertainty" else "")
                   + ("_inmask" if s.input_mask else "")
                   + (f"_when-{s.when}" if s.when != "attention" else "")
                   + (f"_w{t.warmup}{t.warmup_epochs}" if t.warmup != "none" else "")
                   + (f"_{m.attention}" if m.attention != "one_way" else "")
                   + (f"_lc{t.coarse_loss:g}" if t.coarse_loss else "")
                   + (f"_lf{t.fine_loss:g}" if t.fine_loss else ""))
        tag += ("" if m.coarse_head else "_head16") + ("_prior" if m.months_prior else "") \
            + ("_type" if m.type_embedding else "") \
            + (f"_{m.backbone}" if m.backbone != "tiny" else "") \
            + ("_warm" if t.init_from else "") \
            + (f"_mix{t.init_mix_weight:g}" if t.init_mix else "")
        return f"{tag}{'_fzb' if t.freeze_blocks else ''}{f'_tl{t.tune_last}' if t.tune_last else ''}_ep{t.epochs}_seed{t.seed}_{h}"

    def check(self, task_kind: str):
        """Raise on a composition that cannot run."""
        m, s, t = self.model, self.select, self.train
        if m.attention not in ATTENTION or m.coarse_time not in ("season", "month"):
            raise ValueError(f"model.attention {m.attention!r} / coarse_time {m.coarse_time!r}")
        if m.coarse_patch not in (2, 4, 6, 8, 10, 12, 14, 16):
            raise ValueError(f"model.coarse_patch {m.coarse_patch}: 16, 14, 12, 10, 8, 6, 4 or 2")
        if t.warmup not in WARMUP or t.warmup_attention not in ATTENTION:
            raise ValueError(f"train.warmup {t.warmup!r} / warmup_attention {t.warmup_attention!r}")
        if t.init_mix and (not t.init_from or not 0 < t.init_mix_weight <= 1):
            raise ValueError("train.init_mix: with train.init_from, init_mix_weight in (0, 1]")
        if t.mixres_patch and not (self.fixed and m.coarse_time == "season"
                                   and t.mixres_patch < m.coarse_patch
                                   and 0 < t.mixres_share < 1):
            raise ValueError("train.mixres_patch: fixed S<c>Tsea runs, finer than c, share in (0, 1)")
        if (t.coarse_loss or t.fine_loss) and (self.fixed or self.baseline is not None
                                               or t.coarse_loss < 0 or t.fine_loss < 0):
            raise ValueError("train.coarse_loss / fine_loss: MiSTR runs, >= 0")
        if self.fixed:
            if self.baseline is not None or t.warmup != "none" or t.freeze_model:
                raise ValueError("fixed: no baseline, warm-up or frozen model")
            return
        if m.crop_time not in ("month", "season"):
            raise ValueError(f"model.crop_time {m.crop_time!r}: month or season")
        if m.coarse_time == "month" and m.crop_time != "month":
            raise ValueError("model.coarse_time month: crops are the months' own (crop_time month)")
        if self.baseline is not None:
            b = self.baseline
            if (b.method not in ("upsample", "tldr", "apt") or b.tokens not in ("seasons", "months")
                    or b.upsampler not in ("bilinear", "anyup", "upa")
                    or b.space not in ("features", "predictions")
                    or (b.space == "predictions" and b.upsampler == "anyup")
                    or (b.out_px != 1 and (b.method != "upsample" or b.space != "features"
                                           or b.upsampler == "upa"))
                    or m.attention != "joint"):
                raise ValueError(f"baseline {b}: attention joint")
            if not t.init_from:
                raise ValueError("baseline: train.init_from, the fixed-resolution model it starts from")
            if t.compute_split not in ("val", "test"):
                raise ValueError(f"train.compute_split {t.compute_split!r}: val | test")
            if b.space == "predictions" and (t.epochs or not t.freeze_model):
                raise ValueError("training-free baseline: train.epochs=0 train.freeze_model=1")
            if b.method == "tldr" and bool(t.epochs) == t.freeze_model:
                raise ValueError("vid-TLDR: training-free (train.epochs=0 train.freeze_model=1) "
                                 "or fine-tuned with merging (epochs > 0, not frozen)")
            if b.scorer not in ("entropy", "laplacian"):
                raise ValueError(f"baseline.scorer {b.scorer!r}: entropy | laplacian")
            if b.method == "apt" and 2 * m.window_px != m.coarse_patch:
                raise ValueError("baseline apt: model.window_px = model.coarse_patch / 2")
            return
        if s.where not in WHERE or s.when not in WHEN:
            raise ValueError(f"select.where {s.where!r} / when {s.when!r}")
        if s.when == "entropy" and task_kind != "classification":
            raise ValueError("select.when entropy: classification tasks only")
        if (s.extra_steps or s.extra_steps_choices) and s.when != "attention":
            raise ValueError("select.extra_steps / extra_steps_choices: with when attention")
        if s.extra_pick not in ("attention", "disagree"):
            raise ValueError(f"select.extra_pick {s.extra_pick!r}: attention | disagree")
        qset = [float(v) for v in s.percentage_choices.split(",") if v]
        xset = [float(v) for v in s.extra_steps_choices.split(",") if v]
        if (not 0 < s.percentage <= 1 or s.extra_steps < 0 or not all(0 < v <= 1 for v in qset)
                or (xset and min(xset) < 0)):
            raise ValueError("select.percentage (+ choices) in (0, 1], extra_steps (+ choices) >= 0")
        if m.fine_patch and (m.fine_patch >= m.window_px or m.window_px % m.fine_patch):
            raise ValueError("model.fine_patch: a divisor of model.window_px, finer")
        if self.fine_patch >= m.coarse_patch:
            raise ValueError("the fine tokens must be finer than model.coarse_patch")
        if (t.warmup != "none") != (t.warmup_epochs > 0) or (t.warmup != "none" and not (
                t.warmup_epochs < t.epochs and (t.warmup_windows > 0) != (t.warmup == "select")
                and not t.init_from)):
            raise ValueError("train.warmup: warmup_epochs in (0, epochs), warmup_windows > 0 "
                             "(0 for select), no init_from")
        if t.freeze_model:
            raise ValueError("train.freeze_model: baselines only")
        if t.freeze_blocks and (t.head_only or t.freeze_model):
            raise ValueError("train.freeze_blocks: not with head_only / freeze_model")
        if t.tune_last and (t.head_only or t.freeze_model or t.freeze_blocks):
            raise ValueError("train.tune_last: not with head_only / freeze_model / freeze_blocks")


def _off_default(d: dict, dflt: dict, pre: str = "") -> dict:
    """The fields of d (nested) that differ from dflt, NOT_HASHED left out; task always in."""
    out = {}
    for k, v in d.items():
        p = pre + k
        if p in NOT_HASHED:
            continue
        dv = dflt.get(k) if isinstance(dflt, dict) else None
        if isinstance(v, dict) and isinstance(dv, dict):
            sub = _off_default(v, dv, p + ".")
            if sub:
                out[k] = sub
        elif v != dv or p == "task":
            out[k] = v
    return out


def from_dict(cls, d: dict):
    """Nested dataclass from a (partial) dict; unknown keys raise."""
    kw = {}
    names = {f.name: f for f in fields(cls)}
    for k, v in d.items():
        if k not in names:
            raise KeyError(f"{cls.__name__} has no field {k!r}")
        sub = _dataclass_of(names[k].type)
        kw[k] = from_dict(sub, v) if sub is not None and isinstance(v, dict) else v
    return cls(**kw)


def _dataclass_of(tp):
    for c in (ModelConfig, SelectConfig, TrainConfig, BaselineConfig):
        if tp is c or (isinstance(tp, str) and c.__name__ in tp) or c in getattr(tp, "__args__", ()):
            return c
    return None


def apply_overrides(cfg: RunConfig, overrides: list[str]) -> RunConfig:
    """`select.percentage=0.5`, `train.warmup=random`, `baseline=none` (None). A section that is
    None is created with its defaults when a field below it is set."""
    d = cfg.to_dict()
    for o in overrides:
        key, _, raw = o.partition("=")
        if not _:
            raise ValueError(f"override {o!r}: want key=value")
        *path, last = key.split(".")
        node, cls = d, RunConfig
        for p in path:
            sub = _dataclass_of({f.name: f for f in fields(cls)}[p].type)
            if node.get(p) is None:
                node[p] = asdict(sub())
            node, cls = node[p], sub
        ftype = {f.name: f for f in fields(cls)}[last].type
        node[last] = _parse(raw, ftype)
    return from_dict(RunConfig, d)


def _parse(raw: str, tp):
    if raw.lower() in ("none", "null") and "None" in str(tp):     # only for optional fields
        return None
    sub = _dataclass_of(tp)
    if sub is not None:
        return asdict(sub(**json.loads(raw))) if raw.startswith("{") else asdict(sub())
    s = str(tp)
    if "bool" in s:
        return raw.lower() in ("1", "true", "yes")
    if "int" in s and "float" not in s:
        return int(raw)
    if "float" in s:
        return float(raw)
    return raw


def load(path) -> RunConfig:
    """A saved config, either format (pre-rename configs are converted)."""
    d = json.loads(open(path).read()) if not isinstance(path, dict) else path
    return from_legacy_dict(d) if _is_legacy(d) else from_dict(RunConfig, d)


def _is_legacy(d: dict) -> bool:
    return "lr_patch" in d.get("model", {})


def from_legacy_dict(d: dict) -> RunConfig:
    from manyup.mistr import legacy_config as L
    return from_legacy(L.from_dict(L.RunConfig, d))


def from_legacy(old) -> RunConfig:
    """A pre-rename RunConfig (manyup.mistr.legacy_config) -> this one. Raises when the old run
    used an option the cleanup archived."""
    om, osel, ot = old.model, old.select, old.train
    from manyup.mistr.legacy_config import DEAD
    dead = {k: getattr(om, k) for k, v in DEAD.items() if getattr(om, k) != v}
    for k, v in {"init_selector": "", "init_exit": "", "lr_loss": 0.0, "head_lr": 0.0,
                 "season_loss": 0.0, "oracle_mix": "", "epoch_samples": 0}.items():
        if getattr(ot, k) != v:
            dead[f"train.{k}"] = getattr(ot, k)
    if osel.residual or osel.level2 or osel.time_allocator or osel.route_alpha is not None:
        dead["select"] = "scorer / allocator selectors"
    q = osel.quadrant
    if q is not None:
        final = {"mode": "global", "lowspace": "skip", "random": False, "hs_ht": "one",
                 "hs_lt": "one", "space": "crop", "rank": "score", "offgrid": False,
                 "unc": "entropy", "time_thr": 0.0, "time_rank": "space", "joint": 0.0,
                 "q_s_lo": 0.0, "q_s_hi": 0.0, "tx_hi": 0.0}
        dead.update({f"quadrant.{k}": getattr(q, k) for k, v in final.items()
                     if getattr(q, k) != v})
    elif not old.fixed and old.baseline is None:
        dead["select"] = "no quadrant (scorer / allocator selectors)"
    if dead:
        raise ValueError(f"legacy run uses archived options: {dead}")
    attn = {"cross_hr": "one_way", "cross": "fine_reads_coarse", "joint": "joint"}
    model = ModelConfig(backbone=om.model_size, coarse_patch=om.lr_patch,
                        coarse_time="month" if om.month_tokens else "season",
                        window_px=osel.crop_px, fine_patch=om.crop_patch,
                        attention=attn[om.attn], coarse_head=om.coarse_head,
                        months_prior=om.months_prior, type_embedding=om.hr_type)
    select = SelectConfig() if q is None else SelectConfig(
        where=q.where, when=q.when, percentage=q.q_s, extra_steps=q.time_extra,
        percentage_choices=q.q_s_set, extra_steps_choices=q.tx_set)
    warm = "none" if not ot.stage1_epochs else {"label": "oracle", "random": "random"}[ot.stage1_scorer]
    train = TrainConfig(epochs=ot.epochs, lr=ot.lr, batch_size=ot.batch_size, seed=ot.seed,
                        init_from=ot.init_ckpt, warmup=warm, warmup_epochs=ot.stage1_epochs,
                        warmup_windows=ot.stage1_n, warmup_attention=attn[ot.stage1_attn],
                        head_only=ot.head_only, freeze_model=ot.freeze_model,
                        compute_split=ot.compute_split, eval_percentages=ot.eval_budgets,
                        gpu_data=ot.gpu_data, num_workers=ot.num_workers,
                        max_hours=ot.max_hours, limit_batches=ot.limit_batches,
                        compute_batches=ot.compute_batches)
    baseline = None if old.baseline is None else BaselineConfig(**asdict(old.baseline))
    return RunConfig(task=old.task, model=model, select=select, train=train,
                     fixed=old.fixed, baseline=baseline)


__all__ = ["RunConfig", "ModelConfig", "SelectConfig", "TrainConfig", "BaselineConfig",
           "from_dict", "apply_overrides", "load", "from_legacy", "replace"]
