"""The run configuration BEFORE the 2026-11-13 rename (frozen copy of manyup.mistr.config, with
its ModelConfig): reads the configs saved with every earlier checkpoint, and gives their run
names (RunConfig.name), which the results CSVs and old figures key on. New code converts with
manyup.mistr.config.from_legacy. Do not change: names computed here must stay the same.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, field, fields


SCORERS = ("label", "entropy", "residual", "random", "grid", "season_grid", "season_random",
           "none", "entropy_sign", "season_residual", "lossup", "attention")
ALLOCATORS = ("top", "pairs", "season_top", "halves", "every_location", "month_grid")
# what each scorer produces / each allocator needs (window and / or per-season scores)
SCORER_OUT = {"label": {"window", "season"}, "entropy": {"window", "season"},
              "residual": {"window", "season"}, "random": {"window"}, "grid": {"window"},
              "season_grid": {"season"}, "season_random": {"season"}, "none": set(),
              "entropy_sign": {"window", "season"}, "season_residual": {"season"},
              "lossup": {"window", "season"}, "attention": {"season"}}
ALLOC_IN = {"top": {"window"}, "pairs": {"season"}, "season_top": {"season"},
            "halves": {"window", "season"}, "every_location": {"season"}, "month_grid": set()}
KEEPS = {"halves": ("better", "worse", "all"), "every_location": ("half", "one")}
CLASSIFICATION_ONLY = ("entropy", "residual", "entropy_sign", "season_residual", "lossup")


# ModelConfig fields kept for the run names until the rename, archived at these values
DEAD = {"inject_layer": 0, "date_tokens": False, "independent_steps": False, "season_heads": 0,
        "exit_layer": 0, "crop_time": "slot", "time_step": "slot", "second_pass": False,
        "detach_lr": False, "one_pass": False}


@dataclass
class ModelConfig:
    model_size: str = "tiny"       # an OlmoEarth size, or prithvi_tiny / prithvi_100m
    lr_patch: int = 16          # season token patch size (16, 14, 12, 10, 8, 6 or 4)
    # > 0: every picked window is tokenized as its sub-windows of this patch (Windows.split): the
    # selector still picks select.crop_px windows (e.g. ps4 seasons, 4 px windows, ps2 tokens)
    crop_patch: int = 0
    inject_layer: int = 0       # crops join the season tokens before this block
    date_tokens: bool = False   # a learned embedding marking raw-acquisition crops (date_type)
    # per-step tasks: encode every step ALONE (one sequence per (sample, step), no attention
    # across steps), as a single-image model sees a series; uniform tokens only (no crops)
    independent_steps: bool = False
    # > 0: that many per-season heads (one per season slot, copies of the shared head once the
    # weights are loaded) giving each season token's OWN map (selectors.season_maps): what the
    # selectors and the per-season loss (train.season_loss) read; the readout keeps the shared
    season_heads: int = 0
    # who attends to whom once crops join (manyup.mistr.encoder.OneWayEncoder attn): "joint" one sequence
    # per sample; "cross" crop tokens read only the season tokens; "cross_hr" + every crop
    # token of the sample. In both cross modes the season tokens never read crops, so inference
    # reuses the crop-free pass and pays for the crop tokens alone
    attn: str = "joint"
    # > 0: the crop-free pass (what the selectors read) exits after this block through an
    # ExitHead instead of running the whole model; the head is distilled online from the full
    # pass while training (MiSTR.exit_loss), so it tracks the fine-tuned backbone
    exit_layer: int = 0
    # a month crop's time slot: its season's ("slot"), or the season's plus the month's offset
    # from the season's middle in season lengths ("frac": -1/3, 0, 1/3 for 3-month seasons), so
    # the months of one season stay apart in the sin-cos time encoding (Prithvi has no month
    # encoding of its own; OlmoEarth's date crops already use fractional slots)
    crop_time: str = "slot"
    # a token's time step: its slot ("slot": a season its season index, a month crop its season's)
    # or its month index ("month": a month crop its own, a season token its season's mean month),
    # one time axis as in the monthly baselines
    time_step: str = "slot"
    hr_type: bool = True        # False: the crop tokens' learned embedding stays at zero
    months_prior: bool = True   # the readout's log(present months) prior on a season token
    # the head writes a lr_patch x lr_patch map per token (the season token's own footprint;
    # finer tokens area-pool it) instead of 16 x 16 (False; uneven adaptive pooling for season
    # patches that do not divide 16: 14, 12, 10, 6)
    coarse_head: bool = False
    # every month its own token, the monthly images in the season sample's place (the fixed
    # monthly models; legacy finetune_inject --lr_steps all). Only with RunConfig.fixed
    month_tokens: bool = False
    # the crop tokens' own copy of the blocks and final norm, for attn cross / cross_hr, starting
    # from the encoder's weights at stage 2: twice the parameters, the same compute
    second_pass: bool = False
    # attn cross / cross_hr: the blended loss stops at the season tokens, in the crop pass and the
    # readout, so they learn from train.lr_loss alone (with second_pass: no shared blocks)
    detach_lr: bool = False
    # attn cross / cross_hr, training: one season pass, in train mode with gradients, that the
    # selector reads and the crops reuse, instead of a no-grad eval pass and then a second one
    one_pass: bool = False


@dataclass
class ResidualConfig:
    arch: str = "conv"          # conv | hr | xattn | xattn_conv (ResidualScorer inputs)
    train: str = "e2e"          # e2e | oracle | both
    tau: float = 0.5            # Gumbel noise on the picks while training (e2e / both)
    decay: float = 0.5          # both: the oracle weight 1 -> 0 over this share of the epochs
    prior: str = "entropy"      # season_residual: score = z(entropy) + r (entropy) or r alone (none)
    # season_residual capacity (residual.SeasonResidual); the defaults are the arms as first run
    pix_enc: str = "linear"     # linear | conv: the pixel encoder
    month_pool: str = "mean"    # mean | attn: months -> season
    hidden: int = 64            # head width
    depth: int = 1              # head 3x3 conv (MLP hidden) layers
    season_mix: int = 0         # transformer layers across a location's seasons
    pixel: float = 1.0          # lossup: weight of the per-pixel loss regression next to ListNet


@dataclass
class Level2Config:
    patch: int = 4              # finer month crops inside the first layer's (4 or 2 px)
    n: int = 8                  # cells of the patch grid
    pick: str = "oracle"        # oracle | random | entropy (label-free: entropy where +
    #                             attention when) | entropy_r | r_attention (one axis random) |
    #                             entropy0 | entropy0_r (from the crop-free pass, no 2nd pass)
    source: str = "months"      # months: composites | dates: every raw acquisition in them


@dataclass
class QuadrantConfig:
    """selectors.Quadrant: per low-res cell, spatial uncertainty (pooled prediction entropy) x
    temporal uncertainty (entropy of the readout's attention over the cell's seasons)."""
    q_s: float = 0.25           # share of cells "high spatial" (sample: per sample; global: of
    q_t: float = 0.5            # the training distribution); q_t the same for "high temporal"
    mode: str = "sample"        # sample | global (thresholds tracked on the training batches)
    lowspace: str = "skip"      # low spatial + high temporal: skip | lr_all (low-res month tokens
    #                             at every present month of the cell)
    random: bool = False        # training draws q_s ~ U(0, 2 q_s), q_t ~ U(0, 1) per batch (one
    #                             model for every threshold); evaluation uses q_s / q_t
    hs_ht: str = "all"          # high space, high time: every present month (all), or the
    hs_lt: str = "one"          # most-attended season (one) / half the used seasons (half, as
    #                             EveryLocation keep); hs_lt the same for high space, low time
    space: str = "cell"         # u_s per low-res token cell (cell), or per crop window (crop: the
    #                             windows of Entropy + TopWindows on the crop grid)
    rank: str = "weight"        # seasons ranked by the attention weight (score + log months) or
    #                             the readout score alone (score: as the ReadoutAttention scorer);
    #                             oracle: per crop WINDOW, the season(s) whose own low-res map has
    #                             the lowest label loss there (reads the label, also at test)
    # offgrid: each sample's crop count is still its grid windows above the threshold, but the
    # windows are the best non-overlapping crop_px windows at ANY pixel offset (stride-1 mean
    # uncertainty, local-maximum suppression; selectors.Quadrant.offgrid_windows)
    offgrid: bool = False
    unc: str = "entropy"        # spatial uncertainty (classification): pixel entropy, or msr =
    #                             softmax response, 1 - the top class probability
    # > 0: instead of hs_ht / hs_lt, every season whose readout attention at that cell is at
    # least time_thr, always the top-ranked one (each window its own number of seasons)
    time_thr: float = 0.0
    # season budget (space crop, lowspace skip, mode global): the picked windows' top season plus
    # time_extra more (window, season) crops per picked window on average, to the picked windows
    # with the highest spatial uncertainty (time_rank "space": their next season) or to the
    # (picked window, other season) pairs with the highest readout attention ("weight")
    time_extra: float = 0.0
    time_rank: str = "space"
    # > 0: every (window, used season) pair scored log u_s + joint x log(attention), the pairs
    # above one global threshold cropped, as many as q_s x the windows (the one-season budget)
    joint: float = 0.0
    # one model for a range of budgets: training draws q_s log-uniform in [q_s_lo, q_s_hi] per
    # batch (q_s_lo > 0), and time_extra uniform in [0, tx_hi] (tx_hi > 0: the season budget);
    # evaluation uses q_s / time_extra, thresholds refit on val as usual
    q_s_lo: float = 0.0
    q_s_hi: float = 0.0
    tx_hi: float = 0.0
    # discrete versions: training draws q_s / time_extra uniformly from these comma lists
    # (e.g. "0.125,0.25,0.5" / "0,0.2,0.4") per batch; "" = off
    q_s_set: str = ""
    tx_set: str = ""
    # the window selector's signals (selectors.WindowSelector): where uncertainty | random |
    # grid | oracle, when attention | entropy | oracle | random | all
    where: str = "uncertainty"
    when: str = "attention"


@dataclass
class SelectConfig:
    scorer: str = "label"
    allocator: str = "halves"
    keep: str = "better"        # halves: better | worse | all; every_location: half | one
    month_step: int = 2         # month_grid: every month_step-th month at every location
    season_order: str = "low"   # every_location: the lowest-score seasons (low) or highest (high)
    n: int = 8                  # budget: n windows x the sample's present months
    crop_px: int = 8
    loc_stride: int | None = 8  # candidate lattice stride; None: a window centred on every cell
    residual: ResidualConfig | None = None
    level2: Level2Config | None = None
    # space then time (selectors.SpaceTime): scorer + allocator top pick the n locations, then
    # time_scorer + time_allocator (every_location: keep / season_order; month_grid: month_step)
    # pick each location's months. time_allocator None: one selector (scorer + allocator);
    # time_scorer None with month_grid: no scores ("none" parses as None here).
    quadrant: QuadrantConfig | None = None   # the quadrant policy (replaces scorer / allocator)
    time_scorer: str | None = None
    time_allocator: str | None = None
    route_alpha: float | None = None  # selectors.Route: n crops routed between ps8 windows and
    #                                   ps4 cells by entropy mass x alpha for ps4 (inf: ps4 only)
    entropy_T: bool = False     # season entropy with a per-season temperature (SeasonTemperature)
    entropy_T_fit: str = "train"  # its fit: train (NLL of the training batches) | val (the val
    #                               split's NLL after every epoch, exp.mistr.train)


@dataclass
class BaselineConfig:
    """A published method to compare with, in place of the selector (manyup.mistr.baselines).
    Its tokens: model.lr_patch at `tokens`; APT: lr_patch patches split to select.crop_px."""
    method: str = "upsample"    # upsample | tldr | apt
    tokens: str = "seasons"     # seasons | months: what one token sequence step is
    upsampler: str = "anyup"    # upsample: bilinear | anyup | upa
    space: str = "features"     # upsample: features | predictions (the fixed model's probabilities
    #                             on the token grid; bilinear, upa; training-free)
    r: str = "0.25,0.085,0.043"     # tldr: tokens merged per block, shares of the input tokens
    keep: float = 0.5           # apt: share of coarse cells kept coarse (results/<task>/apt.json)


@dataclass
class TrainConfig:
    epochs: int = 50
    lr: float = 1e-3
    batch_size: int | None = None      # None: the task's ps16 batch size
    seed: int = 0
    init_ckpt: str = ""                # checkpoints/<name>.pt to warm start from (legacy or new)
    num_workers: int = 8
    max_hours: float | None = None     # stop before an epoch that would end past this; rerun resumes
    limit_batches: int = 0             # smoke test: a few batches, nothing written to results
    compute_batches: int = 4           # val batches the reported GMACs/sample are traced on
    init_selector: str = ""            # checkpoints/<name>.pt whose selector networks to load
    init_exit: str = ""                # <file>:<key>: model.exit from checkpoints/<file>.pt entry
    # selector schedule (one run instead of a location-oracle checkpoint + a warm start): the
    # first stage1_epochs of the epochs train with the location oracle (label scorer, top
    # stage1_n windows on the crop grid, every present month) and model.attn stage1_attn; then
    # the configured selector and model.attn, optimizer and LR schedule restarted as a warm
    # start (backbone at lr x UNFREEZE_LR_FACTOR), the best val epoch taken from stage 2 only
    stage1_epochs: int = 0
    stage1_n: int = 0
    stage1_attn: str = "joint"
    # stage 1's window scorer: "label" (the location oracle) | "random" (the same number of
    # windows x every present month at random: crop exposure without the oracle's picks)
    stage1_scorer: str = "label"
    lr_loss: float = 0.0               # stage 2: + that weight x the loss of the crop-free output
    head_lr: float = 0.0               # > 0: stage 2's learning rate of the head and the readout
    #                                    <key> (exp.mistr.early_exit_probe heads, e.g. distill_4)
    season_loss: float = 0.0           # weight of the per-season loss: every used season token's
    #                                    OWN map (selectors.season_maps) against the label, on the
    #                                    training forward's season tokens (reaches the backbone)
    season_loss_detach: bool = False   # the per-season loss stops at model.season_heads (detached
    #                                    season tokens): the backbone learns from the task alone
    head_only: bool = False            # backbone frozen, everything else at train.lr (a linear
    #                                    probe on the init_ckpt model: the upsampler baselines)
    compute_split: str = "val"         # the split GMACs are traced on (test: adaptive baselines
    #                                    whose token count differs between val and test)
    freeze_model: bool = False         # train only the selector's networks on the init_ckpt
    #                                    model (frozen, eval mode); epochs=0: evaluate only
    epoch_samples: int = 0             # > 0: each epoch a random subset of that many training
    #                                    samples (legacy --epoch_samples), 0: the whole split
    # oracle mixing (select.quadrant only; one run, no init_ckpt / stage 1): while training, the
    # quadrant's high-space decision comes from the label oracle (each sample's q_s share of
    # crop windows with the highest loss of the crop-free prediction; seasons by attention as
    # always) with probability p, per batch or per crop window, else from the entropy rule;
    # p = oracle_p, annealed linearly to 0 over the first oracle_anneal share of the epochs
    # (0: constant). Evaluation never uses the label.
    oracle_mix: str = ""               # "" | batch | crop
    oracle_p: float = 1.0
    oracle_anneal: float = 0.5
    # after training, test at each "q_s:time_extra" of this comma list (select.quadrant only;
    # thresholds refit on val per budget): one results row each, in the same job
    eval_budgets: str = ""
    # composite on the GPU (manyup.mistr.data): loader workers only read raw frames; the
    # monthly / season means, normalization and masks run on the GPU (same batches, ~4x less
    # CPU). Not for date crops (select.level2 source dates)
    gpu_data: bool = False


@dataclass
class RunConfig:
    task: str = "pastis"
    model: ModelConfig = field(default_factory=ModelConfig)
    select: SelectConfig = field(default_factory=SelectConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    baseline: BaselineConfig | None = None
    # a fixed-resolution model: the season (or, model.month_tokens, month) tokens alone, no
    # selector and no crops (legacy finetune_inject --selector none --readout native_set)
    fixed: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    def name(self) -> str:
        """A readable tag + a hash of everything that defines the run (not num_workers,
        max_hours, limit_batches, compute_batches). Only HASHED fields always enter the hash; a
        field added later enters it only when set away from its default, so adding a field never
        renames existing runs (a chain's later links must find its state file)."""
        d = _hashable(self.to_dict(), _defaults())
        h = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
        s = self.select
        if self.fixed:
            m = self.model
            return (f"fixed_{self.task}_{'mon' if m.month_tokens else 'sea'}_ps{m.lr_patch}"
                    + ("-ch" if m.coarse_head else "")
                    + ("-npr" if not (m.months_prior or m.month_tokens) else "")
                    + f"_ep{self.train.epochs}_seed{self.train.seed}_{h}")
        if self.baseline is not None:
            b = self.baseline
            tag = (f"{b.method}-{b.tokens}" + {"upsample": f"-{b.upsampler}" + ("-pred" if b.space == "predictions" else "")
                                               + ("-lp" if self.train.head_only else ""),
                                               "tldr": f"-r{b.r}", "apt": f"-keep{b.keep:g}"}[b.method])
            geo = f"c{s.crop_px}" if b.method == "apt" else "c0"
            warm = "_warm" if self.train.init_ckpt else ""
            return (f"mixres_{self.task}_ps{self.model.lr_patch}_{tag}_n{s.n}_{geo}{warm}"
                    f"_seed{self.train.seed}_{h}")

        def part(sc, al):
            return (f"{sc}-{al}" + (f"-{s.keep}" if al in KEEPS else "")
                    + (f"{s.month_step}" if al == "month_grid" else "")
                    + ("-high" if s.season_order == "high" and al == "every_location" else ""))
        if s.quadrant is not None:
            q = s.quadrant
            tag = (f"quad{q.mode[0]}-{q.lowspace}-qs{q.q_s:g}-qt{q.q_t:g}"
                   + ("-rand" if q.random else "")
                   + (f"-hh{q.hs_ht}" if q.hs_ht != "all" else "")
                   + (f"-hl{q.hs_lt}" if q.hs_lt != "one" else "")
                   + ("-crop" if q.space == "crop" else "")
                   + ("-score" if q.rank == "score" else "-orT" if q.rank == "oracle" else "")
                   + ("-msr" if q.unc == "msr" else "")
                   + ("-og" if q.offgrid else "")
                   + (f"-tt{q.time_thr:g}" if q.time_thr else "")
                   + (f"-tx{q.time_extra:g}{q.time_rank[0]}" if q.time_extra else "")
                   + (f"-jg{q.joint:g}" if q.joint else "")
                   + (f"-rq{q.q_s_lo:g}-{q.q_s_hi:g}" if q.q_s_lo else "")
                   + (f"-rx{q.tx_hi:g}" if q.tx_hi else "")
                   + (f"-rs{q.q_s_set.replace(',', '_')}" if q.q_s_set else "")
                   + (f"-rt{q.tx_set.replace(',', '_')}" if q.tx_set else ""))
        elif s.time_allocator is None:
            tag = part(s.scorer, s.allocator)
        else:
            tag = f"{s.scorer}-{s.allocator}+{part(s.time_scorer or 'none', s.time_allocator)}"
        if s.residual:
            tag += f"-res{s.residual.train}{s.residual.arch}"
            if s.residual.prior != "entropy":
                tag += f"-{s.residual.prior}prior"
            r = s.residual
            tag += ((f"-p{r.pix_enc}" if r.pix_enc != "linear" else "")
                    + (f"-m{r.month_pool}" if r.month_pool != "mean" else "")
                    + (f"-h{r.hidden}d{r.depth}" if (r.hidden, r.depth) != (64, 1) else "")
                    + (f"-sm{r.season_mix}" if r.season_mix else ""))
        if s.level2:
            tag += (f"-l2{s.level2.source[0]}{s.level2.patch}n{s.level2.n}"
                    f"{dict(oracle='', random='r', entropy='e', entropy_r='er', r_attention='ra', entropy0='e0',
                             entropy0_r='e0r')[s.level2.pick]}")
        if s.route_alpha is not None:
            tag += f"-route{s.route_alpha:g}"
        geo = (f"c{s.crop_px}" + (f"p{self.model.crop_patch}" if self.model.crop_patch else "")
               + (f"s{s.loc_stride}" if s.loc_stride else ""))
        tag += ("-T" + ("v" if s.entropy_T_fit == "val" else "") if s.entropy_T else "") + (f"-sh{self.model.season_heads}"
                                                 if self.model.season_heads else "") \
            + (f"-sl{self.train.season_loss:g}" if self.train.season_loss else "") \
            + ("d" if self.train.season_loss_detach else "") \
            + {"joint": "", "cross": "-xlr", "cross_hr": "-xhr"}[self.model.attn] \
            + (f"-ex{self.model.exit_layer}" if self.model.exit_layer else "") \
            + ("-ctf" if self.model.crop_time == "frac" else "") \
            + ("-tm" if self.model.time_step == "month" else "") \
            + ("" if self.model.hr_type else "-nht") \
            + ("" if self.model.months_prior else "-npr") \
            + ("-ch" if self.model.coarse_head else "") \
            + ("-p2" if self.model.second_pass else "") \
            + ("-dl" if self.model.detach_lr else "") \
            + ("-1p" if self.model.one_pass else "") \
            + (f"-ll{self.train.lr_loss:g}" if self.train.lr_loss else "") \
            + (f"-hl{self.train.head_lr:g}" if self.train.head_lr else "") \
            + (f"-s1o{self.train.stage1_epochs}"
               + {"label": "", "random": "rnd"}[self.train.stage1_scorer]
               + {"joint": "", "cross": "xlr", "cross_hr": "xhr"}[self.train.stage1_attn]
               if self.train.stage1_epochs else "") \
            + (f"-om{self.train.oracle_mix[0]}{self.train.oracle_p:g}a{self.train.oracle_anneal:g}"
               if self.train.oracle_mix else "")
        init = self.train.init_ckpt   # _warmlr: from a fixed-resolution model (no crops)
        warm = (("_warmlr" if "_none_native" in init else "_warm") if init else "") \
            + ("_frozen" if self.train.freeze_model else "")
        return (f"mixres_{self.task}_ps{self.model.lr_patch}_{tag}_n{s.n}_{geo}{warm}"
                f"_seed{self.train.seed}_{h}")

    def check(self, task_kind: str):
        """Raise on a composition that cannot run. What runs (the rest is archived at the git tag
        pre-mistr-cleanup): a fixed-resolution model; a baseline; MiSTR with the window
        selector (select.quadrant), optionally after the warm-up stage (train.stage1_*)."""
        s, m, t = self.select, self.model, self.train
        dead_model = {"inject_layer": 0, "date_tokens": False, "independent_steps": False,
                      "season_heads": 0, "exit_layer": 0, "crop_time": "slot",
                      "time_step": "slot", "second_pass": False, "detach_lr": False,
                      "one_pass": False}
        dead_train = {"init_selector": "", "init_exit": "", "lr_loss": 0.0, "head_lr": 0.0,
                      "season_loss": 0.0, "season_loss_detach": False, "oracle_mix": ""}
        dead_select = {"residual": None, "level2": None, "time_scorer": None,
                       "time_allocator": None, "route_alpha": None, "entropy_T": False}
        for sec, dead in ((m, dead_model), (t, dead_train), (s, dead_select)):
            off = {k: getattr(sec, k) for k, v in dead.items() if getattr(sec, k) != v}
            if off:
                raise ValueError(f"archived options set (git tag pre-mistr-cleanup): {off}")
        if m.attn not in ("joint", "cross", "cross_hr"):
            raise ValueError(f"model.attn {m.attn!r}: joint | cross | cross_hr")
        if self.fixed:
            if self.baseline is not None or t.stage1_epochs or t.freeze_model:
                raise ValueError("fixed: no baseline, warm-up stage or frozen model")
            return
        if m.month_tokens and self.baseline is None:
            raise ValueError("model.month_tokens: fixed models only (baselines: baseline.tokens)")
        if self.baseline is not None:
            b = self.baseline
            if m.coarse_head:
                raise ValueError("baseline: the 16 px head (model.coarse_head off)")
            if (b.method not in ("upsample", "tldr", "apt") or b.tokens not in ("seasons", "months")
                    or b.upsampler not in ("bilinear", "anyup", "upa")
                    or b.space not in ("features", "predictions")
                    or (b.space == "predictions" and b.upsampler == "anyup")
                    or s.quadrant or m.attn != "joint"):
                raise ValueError(f"baseline {b}: no selector options, attn joint")
            if not t.init_ckpt:
                raise ValueError("baseline: train.init_ckpt, the fixed-resolution model it starts from")
            if t.compute_split not in ("val", "test"):
                raise ValueError(f"train.compute_split {t.compute_split!r}: val | test")
            if ((b.method == "tldr" or b.space == "predictions")
                    and (t.epochs or not t.freeze_model)):
                raise ValueError("training-free baseline: train.epochs=0 train.freeze_model=1")
            if b.method == "apt" and 2 * s.crop_px != m.lr_patch:
                raise ValueError("baseline apt: select.crop_px = model.lr_patch / 2 (two scales)")
            return
        q = s.quadrant
        if q is None:
            raise ValueError("MiSTR: select.quadrant (the window selector); the scorer / "
                             "allocator selectors are archived (git tag pre-mistr-cleanup)")
        final = {"mode": "global", "lowspace": "skip", "random": False, "hs_ht": "one",
                 "hs_lt": "one", "space": "crop", "rank": "score", "offgrid": False,
                 "unc": "entropy", "time_thr": 0.0, "time_rank": "space", "joint": 0.0,
                 "q_s_lo": 0.0, "q_s_hi": 0.0, "tx_hi": 0.0}
        off = {k: getattr(q, k) for k, v in final.items() if getattr(q, k) != v}
        if off:
            raise ValueError(f"select.quadrant: archived options set (git tag "
                             f"pre-mistr-cleanup): {off}")
        if q.where not in ("uncertainty", "random", "grid", "oracle") or q.when not in (
                "attention", "entropy", "oracle", "random", "all"):
            raise ValueError(f"select.quadrant where {q.where!r} / when {q.when!r}")
        if q.when == "entropy" and task_kind != "classification":
            raise ValueError("select.quadrant.when entropy: classification tasks only")
        if (q.time_extra or q.tx_set) and q.when != "attention":
            raise ValueError("select.quadrant.time_extra / tx_set: with when attention")
        qset = [float(v) for v in q.q_s_set.split(",") if v]
        tset = [float(v) for v in q.tx_set.split(",") if v]
        if (not 0 < q.q_s <= 1 or q.time_extra < 0 or not all(0 < v <= 1 for v in qset)
                or (tset and min(tset) < 0)):
            raise ValueError("select.quadrant q_s / q_s_set in (0, 1], time_extra / tx_set >= 0")
        cp = m.crop_patch
        if cp and (cp >= s.crop_px or s.crop_px % cp):
            raise ValueError("model.crop_patch: a divisor of select.crop_px, finer")
        if (cp or s.crop_px) >= m.lr_patch:
            raise ValueError("select.crop_px must be finer than model.lr_patch")
        if t.stage1_scorer not in ("label", "random"):
            raise ValueError(f"train.stage1_scorer {t.stage1_scorer!r}: label | random")
        if t.stage1_epochs and not (0 < t.stage1_epochs < t.epochs and t.stage1_n > 0
                                    and t.stage1_attn in ("joint", "cross", "cross_hr")
                                    and not t.init_ckpt and not t.freeze_model):
            raise ValueError("train.stage1_epochs: < epochs, stage1_n > 0, no init_ckpt / freeze")
        if t.freeze_model:
            raise ValueError("train.freeze_model: baselines only")


# the config fields as of 2026-10-23: always hashed (run names of everything launched until then)
HASHED = {
    "task", "model.model_size", "model.lr_patch", "model.inject_layer", "model.date_tokens",
    "select.scorer", "select.allocator", "select.keep", "select.month_step", "select.n",
    "select.crop_px", "select.loc_stride", "select.residual", "select.residual.arch",
    "select.residual.train", "select.residual.tau", "select.residual.decay", "select.level2",
    "select.level2.patch", "select.level2.n", "select.level2.pick", "select.level2.source",
    "train.epochs", "train.lr", "train.batch_size", "train.seed", "train.init_ckpt"}
# fields added to a section hashed whole (quadrant): hashed only when off these defaults
LATE_DEFAULTS = {"select.quadrant.hs_ht": "all", "select.quadrant.hs_lt": "one",
                 "select.quadrant.space": "cell", "select.quadrant.rank": "weight",
                 "select.quadrant.unc": "entropy", "select.quadrant.offgrid": False,
                 "select.quadrant.time_thr": 0.0, "select.quadrant.time_extra": 0.0,
                 "select.quadrant.time_rank": "space", "select.quadrant.joint": 0.0,
                 "select.quadrant.q_s_lo": 0.0, "select.quadrant.q_s_hi": 0.0,
                 "select.quadrant.tx_hi": 0.0, "select.quadrant.q_s_set": "",
                 "select.quadrant.tx_set": "", "select.quadrant.where": "uncertainty",
                 "select.quadrant.when": "attention"}
NOT_HASHED = {"train.num_workers", "train.max_hours", "train.limit_batches",
              "train.compute_batches", "train.compute_split", "train.eval_budgets",
              "train.gpu_data"}


def _defaults() -> dict:
    d = asdict(RunConfig())
    d["select"]["residual"] = asdict(ResidualConfig())
    d["select"]["level2"] = asdict(Level2Config())
    return d


def _hashable(d: dict, dflt: dict, pre: str = "") -> dict:
    out = {}
    for k, v in d.items():
        p = pre + k
        if p in NOT_HASHED or (p in LATE_DEFAULTS and v == LATE_DEFAULTS[p]):
            continue
        dv = dflt.get(k) if isinstance(dflt, dict) else None
        if isinstance(v, dict):
            out[k] = _hashable(v, dv if isinstance(dv, dict) else {}, p + ".")
        elif p in HASHED or v != dv:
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
    """The dataclass in a field annotation like `Level2Config | None`, else None."""
    for c in (ResidualConfig, Level2Config, QuadrantConfig, SelectConfig, TrainConfig,
              ModelConfig, BaselineConfig):
        if tp is c or (isinstance(tp, str) and c.__name__ in tp) or c in getattr(tp, "__args__", ()):
            return c
    return None


def apply_overrides(cfg: RunConfig, overrides: list[str]) -> RunConfig:
    """`select.n=16`, `select.residual.arch=xattn`, `train.init_ckpt=...`, `select.level2=none`
    (None). A section that is None is created with its defaults when a field below it is set."""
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
