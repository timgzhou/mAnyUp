"""manyup.inject: the mixed-resolution OlmoEarth pass reproduces OlmoEarth where it should."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _setup():
    from exp.common import olmo_bootstrap
    olmo_bootstrap.apply()
    from olmoearth_pretrain.data.constants import Modality
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample, MaskValue
    from exp.common.config import MODEL_SIZE_TO_ID
    from manyup.encoders.olmoearth import OlmoEarthEncoder, OlmoEarthInput, _to_device
    from manyup.inject import MixedResOE

    enc = OlmoEarthEncoder(MODEL_SIZE_TO_ID["tiny"], OlmoEarthInput({"S1": "sentinel1"}),
                           16, 64, name="tiny").cuda().eval()
    g = torch.Generator().manual_seed(0)
    B, S, T = 2, 64, 4
    d = {"timestamps": torch.tensor([[[15, m, 2020] for m in (0, 3, 6, 9)]] * B)}
    for name in ("sentinel2_l2a", "sentinel1"):
        C = len(Modality.get(name).band_order)
        d[name] = torch.randn(B, S, S, T, C, generator=g)
        mask = torch.full_like(d[name], MaskValue.ONLINE_ENCODER.value)
        if name == "sentinel2_l2a":
            mask[1, :, :, 2] = MaskValue.MISSING.value            # one missing S2 frame
        d[name + "_mask"] = mask
    sample = _to_device(MaskedOlmoEarthSample(**d), "cuda", torch.bfloat16)
    return enc, MixedResOE(enc.encoder, 6).cuda().eval(), sample


@torch.no_grad()
def test_lr_only_pass_is_olmoearths_series_encoding():
    enc, mix, sample = _setup()
    ref = enc(sample, "series").float()                                        # (B,T,4,4,D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.head_blocks(mix.embed(sample, 16))
        x, _ = mix.tail(lr, None, None)
    out = lr.pooled(x).float()
    assert out.shape == ref.shape
    torch.testing.assert_close(out, ref, atol=1e-2, rtol=1e-2)


@torch.no_grad()
def test_crop_is_encoded_at_its_true_position_and_slot():
    """The encodings a crop receives are those of its location on the full ps4 grid. (Its
    patch embedding differs near the crop border: the FlexiViT embedding resizes the image
    bicubically, so the full image's patches see their neighbours.)"""
    from manyup.encoders.olmoearth import _slice_time, crop_patches
    _, mix, sample = _setup()
    t0 = 1
    one = _slice_time(sample, t0)                                              # T = 1
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 1], [t0, t0], [3, 15], [7, 0]))
    crops = crop_patches(sample, b, t, y, x, 4)

    def encodings(s, **kw):                         # embed() minus the raw patch embedding
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = mix.embed(s, 4, **kw)
            raw = mix.encoder.patch_embeddings.forward(s, 4)
        raw = torch.cat([raw[m].flatten(1, -2) for m in p.dims], 1)[p.keep]
        return p, p.x.float() - raw.float()

    full, full_e = encodings(one)                                              # 16 x 16 grid
    _, crop_e = encodings(crops, slot=torch.zeros(2, dtype=torch.long, device="cuda"),
                          py=4 * y, px=4 * x)
    full_x = torch.zeros(*full.keep.shape, full_e.shape[-1], device="cuda")
    full_x[full.keep] = full_e
    per_mod, i = {}, 0
    for m, shape in full.dims.items():                                         # (B,16,16,1,S,D)
        n = shape[1] * shape[2] * shape[3] * shape[4]
        per_mod[m] = full_x[:, i:i + n].reshape(shape[0], 16, 16, shape[4], -1)
        i += n
    want = torch.cat([torch.cat([per_mod[m][bb, yy, xx] for m in full.dims])
                      for bb, yy, xx in zip(b.tolist(), y.tolist(), x.tolist())])
    torch.testing.assert_close(crop_e, want, atol=1e-2, rtol=1e-2)   # bf16 rounding
    # and a different position or slot is a different encoding
    _, moved = encodings(crops, slot=torch.ones(2, dtype=torch.long, device="cuda"),
                         py=4 * y, px=4 * x + 1)
    assert (moved - want).abs().amax() > 0.1


@torch.no_grad()
def test_injected_crops_only_touch_their_own_sample():
    from manyup.encoders.olmoearth import crop_patches
    _, mix, sample = _setup()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.head_blocks(mix.embed(sample, 16))
        base, _ = mix.tail(lr, None, None)
        b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 0, 0], [0, 1, 3], [0, 5, 9],
                                                             [1, 5, 2]))
        hr = mix.head_blocks(mix.embed(crop_patches(sample, b, t, y, x, 4), 4,
                                       slot=t, py=4 * y, px=4 * x))
        with_hr, hr_out = mix.tail(lr, hr, b)
    n0 = int(lr.seqlens[0])
    assert hr_out.shape == hr.x.shape
    assert not torch.allclose(with_hr[:n0], base[:n0])                        # sample 0 moved
    torch.testing.assert_close(with_hr[n0:], base[n0:], atol=1e-2, rtol=1e-2)  # sample 1 not








def test_cross_attn_selector_takes_any_number_of_steps():
    from manyup.inject import CrossAttnSelector
    D, G = 8, 2
    sel = CrossAttnSelector(D, hidden=16, temporal=True)
    lr = torch.randn(2, G, 4, 4, D)
    for T in (3, 7):                          # months or dates: same weights
        e = torch.randn(2, T, 16, 16, D)
        season = torch.randint(0, G, (2, T))
        present = torch.ones(2, T, dtype=torch.bool)
        present[1, 0] = False
        out = sel(e, e.mean(1, keepdim=True).expand_as(e), lr, season, present,
                  torch.ones(2, G, dtype=torch.bool), torch.randint(0, 12, (2, T)),
                  torch.randint(0, 12, (2, G)))
        assert out.shape == (2, T, 16, 16) and torch.isfinite(out).all()


def _splat_inputs(T=4, G=2, D=6):
    lr = torch.randn(1, G, 4, 4, D)
    season = torch.tensor([[0, 0, 1, 1]])[:, :T]
    present = torch.ones(1, T, dtype=torch.bool)
    hr = torch.full((1, D), 50.0)                                   # one crop, far from lr values
    idx = tuple(torch.tensor([v]) for v in (0, 1, 5, 9))            # (b, t, y, x)
    return lr, torch.ones(1, G, dtype=torch.bool), season, present, hr, idx


def test_splat_at_init_is_close_to_bilinear_plus_overwrite():
    from manyup.inject import GaussianSplatReadout
    lr, lr_valid, season, present, hr, idx = _splat_inputs()
    out = GaussianSplatReadout(6)(lr, lr_valid, season, present, hr, idx)
    assert out.shape == (1, 4, 16, 16, 6)
    assert out[0, 1, 5, 9].mean() > 45                  # the crop dominates its own cell
    assert (out[0, 1, 5, 12].abs() < 10).all()          # 3 cells away: season tokens again
    assert (out[0, 0].abs() < 10).all()                 # no time kernel: other months untouched


def test_splat_without_time_kernel_reads_only_own_season():
    from manyup.inject import GaussianSplatReadout
    lr, lr_valid, season, present, hr, idx = _splat_inputs()
    m = GaussianSplatReadout(6)
    a = m(lr, lr_valid, season, present, hr, idx)
    lr2 = lr.clone()
    lr2[:, 1] += 100.0                                  # season 1 = months 2, 3
    b = m(lr2, lr_valid, season, present, hr, idx)
    torch.testing.assert_close(a[:, :2], b[:, :2])
    assert not torch.allclose(a[:, 2:], b[:, 2:])


def test_space_time_splat_lets_a_crop_inform_the_next_month():
    from manyup.inject import GaussianSplatReadout
    lr, lr_valid, season, present, hr, idx = _splat_inputs()
    m = GaussianSplatReadout(6, temporal=True, guided=True)
    e = torch.randn(1, 4, 16, 16, 6)
    out = m(lr, lr_valid, season, present, hr, idx, e=e)
    no = m(lr, lr_valid, season, present, hr[:0], tuple(i[:0] for i in idx), e=e)
    assert (out[0, 2, 5, 9] - no[0, 2, 5, 9]).abs().mean() > 1.0     # month 2 sees month 1's crop


def test_consecutive_pairs_follow_each_orbit():
    from exp.common.heads import consecutive_pairs
    present = torch.tensor([[True, True, False, True, True]])
    orbit = torch.tensor([[1, 2, 1, 1, 2]])
    assert consecutive_pairs(present, orbit)[0].tolist() == [[0, 3], [1, 4]]


def test_pair_head_ignores_pairs_without_change():
    from exp.common.heads import Pa2PxHead
    head = Pa2PxHead("pair_diff", 4, 2, 4)
    tok = torch.randn(1, 3, 2, 2, 4)
    tok[:, 1] = tok[:, 0]                                   # no change between steps 0 and 1
    one = head(tok, None, torch.tensor([[[0, 1], [-1, -1]]]))
    bias = head.linear.bias.view(2, 4, 4).repeat(1, 2, 2)
    torch.testing.assert_close(one[0], bias)                # zero difference -> the bias only
    two = head(tok, None, torch.tensor([[[0, 1], [1, 2]]]))
    assert not torch.allclose(two, one)


def test_pair_head_backprops_with_a_pairless_sample():
    from exp.common.heads import Pa2PxHead
    head = Pa2PxHead("pair_diffmean", 4, 3, 4)
    tok = torch.randn(2, 3, 2, 2, 4, requires_grad=True)
    out = head(tok, None, torch.tensor([[[0, 1]], [[-1, -1]]]))
    out.sum().backward()
    assert torch.isfinite(tok.grad).all() and torch.isfinite(out).all()


def test_seasons_used_ignores_padded_steps():
    from manyup.seasonal import seasons_used
    season = torch.tensor([[0, 0, 1, 0, -1]])               # steps 3, 4 are batch padding
    present = torch.tensor([[True, True, True, False, False]])
    assert seasons_used(season, present, 3)[0].tolist() == [True, True, False]



def _cellattn_inputs(B=2, NS=4, D=16):
    lr = torch.randn(B, NS, 4, 4, D)
    lr_valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    b, t = torch.tensor([0, 0, 1]), torch.tensor([1, 5, 2])
    y, x = torch.tensor([3, 3, 15]), torch.tensor([7, 8, 0])
    return lr, lr_valid, torch.randn(3, D), (b, t, y, x)


def test_cellattn_without_crops_is_the_season_mean_nearby():
    from manyup.inject import CellAttnReadout
    lr, lr_valid, hr, idx = _cellattn_inputs()
    m = CellAttnReadout(16)
    out = m(lr, lr_valid, hr[:0], tuple(i[:0] for i in idx))
    # at init every weight is the season Gaussian (sig 2 cells, same log_w): cell (5, 5)
    # (centre 5.5, 5.5) = Gaussian-weighted mean of the 3x3 ps16 tokens (centres 4j + 2) of
    # every used season
    c = torch.arange(3) * 4 + 2.0                                   # ps16 rows/cols 0..2
    wy = torch.exp(-0.5 * ((5.5 - c) / 2) ** 2)
    wgt = (wy[:, None] * wy[None, :])[None].expand(3, 3, 3)         # (seasons, 3, 3)
    want = (wgt[..., None] * lr[0, :3, 0:3, 0:3]).sum((0, 1, 2)) / wgt.sum()
    torch.testing.assert_close(out[0, 5, 5], want, atol=1e-5, rtol=1e-4)
    assert torch.isfinite(out).all()
    # an unused season never contributes
    lr2 = lr.clone(); lr2[0, 3] = 1e3
    assert torch.allclose(m(lr2, lr_valid, hr[:0], tuple(i[:0] for i in idx))[0], out[0])


def test_cellattn_crops_reach_only_nearby_cells():
    from manyup.inject import CellAttnReadout
    lr, lr_valid, hr, idx = _cellattn_inputs()
    m = CellAttnReadout(16)
    no = m(lr, lr_valid, hr[:0], tuple(i[:0] for i in idx))
    out = m(lr, lr_valid, hr, idx)
    changed = (out - no).abs().amax(-1) > 1e-6                     # (B, H, W)
    assert changed[0, 3, 7] and changed[0, 3, 8] and changed[1, 15, 0]
    assert changed[0, 2:5, 6:10].sum() == changed[0].sum()        # radius 1 around (3,7),(3,8)
    assert changed[1, 14:16, 0:2].sum() == changed[1].sum()
    # a heavily down-gated crop fades out
    gated = m(lr, lr_valid, hr, idx, hr_logw=torch.full((3,), -30.0))
    assert torch.allclose(gated, no, atol=1e-5)


@torch.no_grad()
def test_tail_multi_equals_tail_on_the_union_of_crop_sets():
    from manyup.encoders.olmoearth import crop_patches
    from manyup.inject import Packed
    _, mix, sample = _setup()
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 1, 0, 1], [0, 1, 3, 2],
                                                         [0, 5, 9, 1], [1, 5, 2, 7]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = mix.head_blocks(mix.embed(sample, 16))
        hr = mix.head_blocks(mix.embed(crop_patches(sample, b, t, y, x, 4), 4,
                                       slot=t, py=4 * y, px=4 * x))
        lr_one, hr_one = mix.tail(lr, hr, b)
        # the same crops as two sets: crops 0-1 and 2-3
        cut = int(hr.seqlens[:2].sum())
        sets = [(Packed(hr.x[:cut], hr.seqlens[:2], hr.keep[:2], hr.dims, hr.masks), b[:2]),
                (Packed(hr.x[cut:], hr.seqlens[2:], hr.keep[2:], hr.dims, hr.masks), b[2:])]
        lr_two, (h1, h2) = mix.tail_multi(lr, sets)
    # same tokens per sequence, in a different order inside it: equal up to bf16 attention noise
    torch.testing.assert_close(lr_two, lr_one, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(torch.cat([h1, h2]), hr_one, atol=3e-2, rtol=3e-2)


def test_within_places_a_step_inside_its_parent_step():
    from manyup.mixres.data import within
    ts, te = torch.tensor([[0, 31, 61]]), torch.tensor([[30, 60, 91]])      # 3 months
    f = within(ts, te, torch.tensor([[0]]), torch.tensor([[91]]), torch.zeros(1, 3, dtype=torch.long))
    assert f[0, 0] < -0.3 and abs(f[0, 1]) < 0.02 and f[0, 2] > 0.3       # early / mid / late
    assert within(ts, te, torch.tensor([[0]]), torch.tensor([[91]]),
                  torch.tensor([[0, -1, 0]]))[0, 1] == 0                  # no parent -> 0








@pytest.mark.parametrize("which", ["cellattn", "splat"])
def test_overlap_readouts_read_only_overlapping_tokens(which):
    """Overlap-only readouts: cell (5, 5) ignores a crop at the neighbouring cell (5, 6) and
    the season tokens of the neighbouring ps16 cell; it does read the crop at (5, 5)."""
    from manyup.inject import CellAttnReadout, GaussianSplatReadout
    torch.manual_seed(0)
    B, NS, h, T, D = 1, 2, 4, 4, 8
    ro = (CellAttnReadout(D, overlap=True) if which == "cellattn"
          else GaussianSplatReadout(D, temporal=True, overlap=True))
    lr = torch.randn(B, NS, h, h, D)
    lr_valid = torch.ones(B, NS, dtype=torch.bool)
    season, present = torch.tensor([[0, 0, 1, 1]]), torch.ones(B, T, dtype=torch.bool)

    def run(lr, hr, y, x):
        idx = tuple(torch.tensor(v, dtype=torch.long)
                    for v in ([0] * len(y), [1] * len(y), y, x))
        with torch.no_grad():
            if which == "cellattn":
                return ro(lr, lr_valid, hr, idx)                                  # (B, H, W, D)
            return ro(lr, lr_valid, season, present, hr, idx).mean(1)             # time mean

    hr = torch.randn(1, D)
    ref = run(lr, hr[:0], [], [])
    assert torch.allclose(run(lr, hr, [5], [6])[0, 5, 5], ref[0, 5, 5])          # neighbour crop
    assert not torch.allclose(run(lr, hr, [5], [5])[0, 5, 5], ref[0, 5, 5])      # own crop
    lr2 = lr.clone()
    lr2[:, :, 1, 2] += 1.0                          # ps16 cell (1, 2) neighbours (1, 1) = (5, 5)
    assert torch.allclose(run(lr2, hr[:0], [], [])[0, 5, 5], ref[0, 5, 5])




@pytest.mark.parametrize("ps", [8, 16])
@torch.no_grad()
def test_ps8_ps16_crops_are_encoded_at_their_true_position(ps):
    """As for ps4: a ps8 / ps16 crop's encodings are those of its place on the full ps8 / ps16
    grid of its frame."""
    from manyup.encoders.olmoearth import _slice_time, crop_patches
    _, mix, sample = _setup()
    g = 64 // ps
    one = _slice_time(sample, 1)
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 1], [1, 1], [g - 1, 0], [1, g - 1]))
    crops = crop_patches(sample, b, t, y, x, ps)

    def encodings(s, **kw):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = mix.embed(s, ps, **kw)
            raw = mix.encoder.patch_embeddings.forward(s, ps)
        raw = torch.cat([raw[m].flatten(1, -2) for m in p.dims], 1)[p.keep]
        return p, p.x.float() - raw.float()

    full, full_e = encodings(one)
    _, crop_e = encodings(crops, slot=torch.zeros(2, dtype=torch.long, device="cuda"),
                          py=ps * y, px=ps * x)
    full_x = torch.zeros(*full.keep.shape, full_e.shape[-1], device="cuda")
    full_x[full.keep] = full_e
    per_mod, i = {}, 0
    for m, shape in full.dims.items():
        n = shape[1] * shape[2] * shape[3] * shape[4]
        per_mod[m] = full_x[:, i:i + n].reshape(shape[0], g, g, shape[4], -1)
        i += n
    want = torch.cat([torch.cat([per_mod[m][bb, yy, xx] for m in full.dims])
                      for bb, yy, xx in zip(b.tolist(), y.tolist(), x.tolist())])
    torch.testing.assert_close(crop_e, want, atol=1e-2, rtol=1e-2)


def test_native_set_readout_footprints():
    """A ps8 crop (footprint 2x2 ps4 cells) and a ps16 crop (4x4) reach exactly the cells of
    their footprint, each cell getting its 4x4 px part of the crop's head map pooled to the
    footprint size."""
    import torch.nn.functional as F
    from manyup.mixres.decoder import NativeSetReadout
    g = torch.Generator().manual_seed(4)
    B, NS, h, T, D, C = 1, 2, 4, 4, 8, 2
    lin = torch.nn.Linear(D, C * 16 * 16)
    ro = NativeSetReadout(D)
    ro.score = torch.nn.Sequential(torch.nn.Identity(), torch.nn.Linear(D, 1))
    with torch.no_grad():                     # score = feature channel 0: crops dominate
        ro.score[1].weight.zero_()
        ro.score[1].bias.zero_()
        ro.score[1].weight[0, 0] = 1.0
    lr_F = torch.randn(B, NS, h, h, D, generator=g)
    lr_F[..., 0] = 0.0
    season, present = torch.tensor([[0, 0, 1, 1]]), torch.ones(1, T, dtype=torch.bool)
    tok = torch.randn(2, D, generator=g)
    tok[:, 0] = 100.0
    idx = (torch.tensor([0, 0]), torch.tensor([0, 2]), torch.tensor([2, 8]), torch.tensor([6, 0]))
    size = torch.tensor([2, 4])                 # ps8 at cells (2..3, 6..7); ps16 at (8..11, 0..3)
    with torch.no_grad():
        base = ro(lin, lr_F, season, present, tok[:0], tuple(v[:0] for v in idx))
        got = ro(lin, lr_F, season, present, tok, idx, None, size)
        m8 = F.avg_pool2d(lin(tok[0]).view(1, C, 16, 16), 2)[0]              # (C, 8, 8)
        m16 = lin(tok[1]).view(C, 16, 16)
    # ps8 footprint: pixels 8..15 rows, 24..31 cols; ps16: rows 32..47, cols 0..15
    assert torch.allclose(got[0, :, 8:16, 24:32], m8, atol=1e-4)
    assert torch.allclose(got[0, :, 32:48, 0:16], m16, atol=1e-4)
    outside = torch.ones(64, 64, dtype=torch.bool)
    outside[8:16, 24:32] = False
    outside[32:48, 0:16] = False
    assert torch.allclose(got[0][:, outside], base[0][:, outside], atol=1e-6)


def test_native_set_leave_one_out_equals_rerunning_without_the_crop():
    """--joint's in-context value: removing crop j's weight from its cell's softmax pool,
    (out - w_j L_j) / (1 - w_j), equals the readout re-run without crop j."""
    from einops import rearrange
    from manyup.mixres.decoder import NativeSetReadout
    g = torch.Generator().manual_seed(5)
    B, NS, h, T, D, C = 2, 4, 4, 6, 8, 3
    lin = torch.nn.Linear(D, C * 16 * 16)
    ro = NativeSetReadout(D)
    with torch.no_grad():
        ro.score[1].weight.normal_(generator=g)
    lr_F = torch.randn(B, NS, h, h, D, generator=g)
    season = torch.tensor([[0, 0, 1, 2, 3, 3], [0, 1, 1, 2, -1, -1]])
    present = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0]]).bool()
    b, t = torch.tensor([0, 0, 0, 1]), torch.tensor([0, 1, 5, 2])
    y, x = torch.tensor([6, 6, 2, 9]), torch.tensor([9, 9, 3, 1])       # two crops share a cell
    tok = torch.randn(4, D, generator=g)
    with torch.no_grad():
        _, (wgt, cand, out, idx) = ro(lin, lr_F, season, present, tok, (b, t, y, x), parts=True)
        for j in range(4):
            q = y[j] * 16 + x[j]
            m = (idx[b[j], q] == j).nonzero()[0, 0]
            w, L = wgt[b[j], q, NS + m], cand[b[j], q, NS + m]
            loo = (out[b[j], q] - w * L) / (1 - w)
            keep = torch.arange(4) != j
            ref = ro(lin, lr_F, season, present, tok[keep], tuple(v[keep] for v in (b, t, y, x)))
            ref = rearrange(ref, "b k (y i) (x j) -> b (y x) k (i j)", i=4, j=4)[b[j], q]
            assert torch.allclose(loo, ref, atol=1e-5)


def _time_setup(seed=6):
    g = torch.Generator().manual_seed(seed)
    B, NS, h, T, D = 1, 3, 4, 6, 8
    lr = torch.randn(B, NS, h, h, D, generator=g)
    lr_valid = torch.ones(B, NS, dtype=torch.bool)
    season = torch.tensor([[0, 0, 1, 1, 2, 2]])
    present = torch.ones(B, T, dtype=torch.bool)
    frac = torch.tensor([[-0.25, 0.25, -0.25, 0.25, -0.25, 0.25]])
    return g, lr, lr_valid, season, present, frac, D


@pytest.mark.parametrize("mode", ["gauss", "query"])
def test_time_set_readout_reads_only_overlapping_tokens(mode):
    from manyup.inject import TimeSetReadout
    g, lr, lr_valid, season, present, frac, D = _time_setup()
    ro = TimeSetReadout(D, mode)
    hr = torch.randn(1, D, generator=g)

    def run(lr, y, x):
        idx = tuple(torch.tensor(v, dtype=torch.long) for v in ([0] * len(y), [1] * len(y), y, x))
        with torch.no_grad():
            return ro(lr, lr_valid, season, present, frac, hr[:len(y)], idx)     # (B,T,H,W,D)

    ref = run(lr, [], [])
    assert torch.allclose(run(lr, [5], [6])[0, :, 5, 5], ref[0, :, 5, 5])        # neighbour crop
    assert not torch.allclose(run(lr, [5], [5])[0, :, 5, 5], ref[0, :, 5, 5])    # own crop
    lr2 = lr.clone()
    lr2[:, :, 1, 2] += 1.0                                                      # neighbour ps16
    assert torch.allclose(run(lr2, [], [])[0, :, 5, 5], ref[0, :, 5, 5])


def test_time_splat_gives_two_dates_of_one_slot_different_slices():
    """The GEOID zero-diff problem: with a crop at t = 1 (slot 0, frac +0.25), dates 0 and 1 of
    slot 0 read different mixtures, and date 1 (the crop's own time) leans on the crop more."""
    from manyup.inject import TimeSetReadout
    g, lr, lr_valid, season, present, frac, D = _time_setup()
    ro = TimeSetReadout(D, "gauss")
    hr = torch.randn(1, D, generator=g)
    idx = tuple(torch.tensor([v]) for v in (0, 1, 5, 5))
    with torch.no_grad():
        wgt, feat, crop_of = ro.weights(lr, lr_valid, season, present, frac, hr, idx)
    q = 5 * 16 + 5
    NS = lr.shape[1]
    w_crop = wgt[0, :, q, NS]                                                   # crop weight per step
    assert w_crop[1] > w_crop[0] > w_crop[2]                                    # own time > same slot > next
    assert not torch.allclose(wgt[0, 0, q], wgt[0, 1, q])








@torch.no_grad()
def test_pos_center_and_box():
    """pos "center": a crop sits at its centre in the lr frame (a ps4 crop 6 px up-left of its
    corner, a ps16 crop where it was). pos "box": the corner model at init, another once the
    bottom-right map is non-zero, on lr tokens and crops alike."""
    from manyup.encoders.olmoearth import crop_patches
    from manyup.inject import MixedResOE
    _, mix, sample = _setup()
    center = MixedResOE(mix.encoder, 6, "center", 16).cuda().eval()
    box = MixedResOE(mix.encoder, 6, "box", 16).cuda().eval()
    b, t = (torch.tensor(v, device="cuda") for v in ([0, 1], [1, 1]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for ps, y, x in ((4, [3, 15], [7, 2]), (8, [1, 7], [3, 2]), (16, [0, 3], [2, 1])):
            y, x = torch.tensor(y, device="cuda"), torch.tensor(x, device="cuda")
            crops = crop_patches(sample, b, t, y, x, ps)
            kw = dict(slot=t, py=y * ps, px=x * ps)
            ref = mix.embed(crops, ps, **kw).x.float()
            off = (ps - 16) / 2
            want = mix.embed(crops, ps, slot=t, py=y * ps + off, px=x * ps + off).x.float()
            got = center.embed(crops, ps, **kw).x.float()
            torch.testing.assert_close(got, want, atol=1e-2, rtol=1e-2)
            assert ((got - ref).abs().amax() > 0.1) == (ps != 16)
            torch.testing.assert_close(box.embed(crops, ps, **kw).x.float(), ref)
        lr_ref = mix.embed(sample, 16).x.float()
        torch.testing.assert_close(box.embed(sample, 16).x.float(), lr_ref)
        torch.nn.init.normal_(box.box.weight, std=0.1)
        torch.clear_autocast_cache()          # autocast keeps the bf16 copy of the old weight
        assert (box.embed(sample, 16).x.float() - lr_ref).abs().amax() > 0.1
        # the bottom-right corner tells a ps8 from a ps4 crop at the same top-left pixel
        z = torch.zeros(2, dtype=torch.long, device="cuda")
        d = [box.embed(crop_patches(sample, b, t, z, z, ps), ps, slot=t, py=z, px=z).x.float()
             - mix.embed(crop_patches(sample, b, t, z, z, ps), ps, slot=t, py=z, px=z).x.float()
             for ps in (4, 8)]
        assert (d[0] - d[1]).abs().amax() > 0.1


@torch.no_grad()
def test_doy_encoding():
    """doy: the plain model at init; once the map is non-zero, two dates of one month (same
    slot, same month encoding) get different encodings, lr tokens move too."""
    from manyup.encoders.olmoearth import crop_patches
    from manyup.inject import MixedResOE, doy_encoding
    _, mix, sample = _setup()
    ts = torch.tensor([[1, 0, 2020], [31, 11, 2019], [15, 6, 2020]])
    e = doy_encoding(ts, 48)
    assert e.shape == (3, 48)
    torch.testing.assert_close(e[0, :24], torch.zeros(24), atol=1e-5, rtol=0)         # 1 Jan: angle 0
    assert (e[0] - e[1]).abs().amax() < 0.5 and (e[0] - e[2]).abs().amax() > 1.5   # cyclic
    doy = MixedResOE(mix.encoder, 6, doy=True).cuda().eval()
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 1], [1, 1], [3, 9], [7, 2]))
    crops = crop_patches(sample, b, t, y, x, 4)
    later = crops._replace(timestamps=crops.timestamps + torch.tensor([10, 0, 0], device="cuda"))
    kw = dict(slot=t, py=y * 4, px=x * 4)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref, lr_ref = mix.embed(crops, 4, **kw).x.float(), mix.embed(sample, 16).x.float()
        torch.testing.assert_close(mix.embed(later, 4, **kw).x.float(), ref)   # OlmoEarth: no day
        torch.testing.assert_close(doy.embed(crops, 4, **kw).x.float(), ref)
        torch.testing.assert_close(doy.embed(sample, 16).x.float(), lr_ref)
    torch.nn.init.normal_(doy.doy.weight, std=0.1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, c = doy.embed(crops, 4, **kw).x.float(), doy.embed(later, 4, **kw).x.float()
        assert (a - c).abs().amax() > 0.1
        assert (doy.embed(sample, 16).x.float() - lr_ref).abs().amax() > 0.1


@torch.no_grad()
@pytest.mark.parametrize("attn", ["oneway", "overlap"])
def test_oneway_attention(attn):
    """attn "oneway" / "overlap": the lr tokens are the crop-free model's, and each crop is what
    the blocks give it in a sequence of [its lr context at that depth, the crop] -- the context
    rows being reset to the lr pass's states before every block."""
    from olmoearth_pretrain.nn.utils import get_cumulative_sequence_lengths
    from manyup.encoders.olmoearth import crop_patches
    from manyup.inject import MixedResOE, Packed, _positions
    _, mix, sample = _setup()
    one = MixedResOE(mix.encoder, 6, attn=attn).cuda().eval()
    torch.nn.init.normal_(one.hr_type, std=0.5)
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 0, 1, 1, 1], [0, 1, 2, 3, 3],
                                                         [0, 5, 9, 15, 2], [1, 5, 2, 15, 8]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = one.head_blocks(one.embed(sample, 16))
        base, _ = one.tail(lr, None, None)
        hr = one.head_blocks(one.embed(crop_patches(sample, b, t, y, x, 4), 4,
                                       slot=t, py=4 * y, px=4 * x))
        assert len(set(hr.seqlens.tolist())) > 1            # the missing S2 frame: a shorter crop
        lr_x, hr_x = one.tail(lr, hr, b)
        cut = int(hr.seqlens[:2].sum())                     # two crop sets = their union
        sets = [(Packed(hr.x[:cut], hr.seqlens[:2], hr.keep[:2], hr.dims, hr.masks, hr.yx[:2]), b[:2]),
                (Packed(hr.x[cut:], hr.seqlens[2:], hr.keep[2:], hr.dims, hr.masks, hr.yx[2:]), b[2:])]
        _, (h1, h2) = one.tail_multi(lr, sets)
        torch.testing.assert_close(lr_x.float(), base.float())
        torch.testing.assert_close(torch.cat([h1, h2]).float(), hr_x.float(), atol=2e-2, rtol=2e-2)

        l_s, _ = _positions(lr.seqlens)
        cell = one._lr_cells(lr)
        c_tok, _ = _positions(hr.seqlens)
        blocks = one.encoder.blocks[one.L:]
        want = []
        for c in range(len(b)):
            ctx = l_s == b[c]
            if attn == "overlap":
                ctx = ctx & (cell == (y[c] * 4 // 16) * 4096 + x[c] * 4 // 16)
                assert ctx.sum() and ctx.sum() < (l_s == b[c]).sum()
            xl, xc = lr.x, (hr.x[c_tok == c] + one.hr_type).to(lr.x.dtype)
            cu = get_cumulative_sequence_lengths(lr.seqlens)
            for blk in blocks:
                seq = torch.cat([xl[ctx], xc])
                n = torch.tensor([len(seq)], device="cuda")
                out = blk(x=seq, cu_seqlens=get_cumulative_sequence_lengths(n),
                          max_seqlen=len(seq), attn_mask=None, rope_positions=None)
                xc = out[int(ctx.sum()):]
                xl = blk(x=xl, cu_seqlens=cu, max_seqlen=int(lr.seqlens.max()), attn_mask=None,
                         rope_positions=None)
            want.append(one.encoder.norm(xc))
    torch.testing.assert_close(hr_x.float(), torch.cat(want).float(), atol=3e-2, rtol=3e-2)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        joint = mix.tail(lr, hr, b)[1].float()
    assert (hr_x.float() - joint).abs().amax() > 0.1                      # not the joint pass


@torch.no_grad()
@pytest.mark.parametrize("mode", ["oneway", "overlap"])
def test_head_attn(mode):
    """head_attn: in blocks [0, L) the lr pass is untouched and a crop is what the blocks give
    it next to [its lr context at that depth]; with L = all blocks it is attn `mode` at L = 0;
    after block L the pass is the joint one on those crop tokens."""
    from olmoearth_pretrain.nn.utils import get_cumulative_sequence_lengths
    from manyup.encoders.olmoearth import crop_patches
    from manyup.inject import MixedResOE, Packed, _positions
    _, mix, sample = _setup()                                                  # L = 6, alone
    head = MixedResOE(mix.encoder, 6, head_attn=mode).cuda().eval()
    n = len(mix.encoder.blocks)
    full = MixedResOE(mix.encoder, n, head_attn=mode).cuda().eval()
    tail0 = MixedResOE(mix.encoder, 0, attn=mode).cuda().eval()
    with pytest.raises(ValueError):
        MixedResOE(mix.encoder, 0, head_attn=mode)
    for m in (head, full, tail0, mix):
        m.hr_type.data = torch.linspace(-0.5, 0.5, 192, device="cuda")
    b, t, y, x = (torch.tensor(v, device="cuda") for v in ([0, 0, 1, 1, 1], [0, 1, 2, 3, 3],
                                                         [0, 5, 9, 15, 2], [1, 5, 2, 15, 8]))
    crops = crop_patches(sample, b, t, y, x, 4)
    kw = dict(slot=t, py=4 * y, px=4 * x)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lr = head.head_blocks(head.embed(sample, 16))
        torch.testing.assert_close(lr.x.float(), mix.head_blocks(mix.embed(sample, 16)).x.float())
        e = head.embed(crops, 4, **kw)
        hr = head.head_blocks(e, lr, b)
        assert hr.typed and len(lr.trace) == 6
        l_s, _ = _positions(lr.seqlens)
        cell, (c_tok, _) = head._lr_cells(lr), _positions(e.seqlens)
        want = []
        for c in range(len(b)):
            ctx = l_s == b[c]
            if mode == "overlap":
                ctx = ctx & (cell == (y[c] * 4 // 16) * 4096 + x[c] * 4 // 16)
            xc = (e.x[c_tok == c] + head.hr_type).to(lr.x.dtype)
            for blk, xl in zip(head.encoder.blocks, lr.trace):
                seq = torch.cat([xl[ctx], xc])
                cu = get_cumulative_sequence_lengths(torch.tensor([len(seq)], device="cuda"))
                xc = blk(x=seq, cu_seqlens=cu, max_seqlen=len(seq), attn_mask=None,
                         rope_positions=None)[int(ctx.sum()):]
            want.append(xc)
        torch.testing.assert_close(hr.x.float(), torch.cat(want).float(), atol=3e-2, rtol=3e-2)
        # the tail is the joint pass on these tokens (hr_type not added twice)
        lr_x, hr_x = head.tail(lr, hr, b)
        plain = Packed((hr.x.float() - head.hr_type).to(hr.x.dtype), hr.seqlens, hr.keep,
                       hr.dims, hr.masks)
        ref_lr, ref_hr = mix.tail(lr, plain, b)
        torch.testing.assert_close(lr_x.float(), ref_lr.float(), atol=3e-2, rtol=3e-2)
        torch.testing.assert_close(hr_x.float(), ref_hr.float(), atol=3e-2, rtol=3e-2)
        # L = every block: the one-way tail at L = 0
        lr_f = full.head_blocks(full.embed(sample, 16))
        a_lr, a_hr = full.tail(lr_f, full.head_blocks(full.embed(crops, 4, **kw), lr_f, b), b)
        lr_0 = tail0.head_blocks(tail0.embed(sample, 16))
        b_lr, b_hr = tail0.tail(lr_0, tail0.head_blocks(tail0.embed(crops, 4, **kw)), b)
        torch.testing.assert_close(a_lr.float(), b_lr.float(), atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(a_hr.float(), b_hr.float(), atol=1e-2, rtol=1e-2)


def test_native_set_offgrid_matches_grid():
    """NativeSetReadout with pixel positions (--jitter): on-grid pixels reproduce the per-cell
    pool exactly; an off-grid crop only changes the pixels it covers."""
    import torch
    from torch import nn
    from manyup.mixres.decoder import NativeSetReadout
    torch.manual_seed(0)
    B, NS, D, C, N = 2, 4, 8, 3, 40
    ro = NativeSetReadout(D)
    nn.init.normal_(ro.score[1].weight)
    lin = nn.Linear(D, C * 256)
    lr_F = torch.randn(B, NS, 4, 4, D)
    season = torch.arange(12)[None].expand(B, 12) // 3
    present = torch.ones(B, 12, dtype=torch.bool)
    hr = torch.randn(N, D)
    b, t = torch.randint(0, B, (N,)), torch.randint(0, 12, (N,))
    y, x = torch.randint(0, 16, (N,)), torch.randint(0, 16, (N,))
    ref, (w0, _, o0, _) = ro(lin, lr_F, season, present, hr, (b, t, y, x), parts=True)
    out, (w1, _, o1, cid) = ro(lin, lr_F, season, present, hr, (b, t, y, x), parts=True,
                               hr_px=(y * 4, x * 4))
    assert torch.allclose(ref, out, atol=1e-5) and torch.allclose(o0, o1, atol=1e-5)
    assert w1.ndim == 4 and torch.allclose(w1[..., 0], w0, atol=1e-6)
    # one crop, 2 px right and 1 px down of cell (3, 5) of sample 0
    one = (torch.tensor([0]), torch.tensor([0]), torch.tensor([3]), torch.tensor([5]))
    base = ro(lin, lr_F, season, present, hr[:0], tuple(v[:0] for v in one))
    off = ro(lin, lr_F, season, present, hr[:1], one, torch.tensor([10.0]),      # a heavy crop
             hr_px=(torch.tensor([13]), torch.tensor([22])))
    changed = (off - base).abs().sum(1) > 1e-3                       # (B, 64, 64)
    want = torch.zeros_like(changed)
    want[0, 13:17, 22:26] = True
    assert (changed == want).all()


def test_native_set_ps16_window_matches_grid():
    """hr_fp = 16: a ps16 crop given by its top-left pixel == the same crop as a 4 x 4-cell
    footprint on the grid (hr_size 4)."""
    import torch
    from torch import nn
    from manyup.mixres.decoder import NativeSetReadout
    torch.manual_seed(1)
    B, NS, D, C, N = 2, 4, 8, 3, 30
    ro = NativeSetReadout(D)
    nn.init.normal_(ro.score[1].weight)
    lin = nn.Linear(D, C * 256)
    lr_F = torch.randn(B, NS, 4, 4, D)
    season = torch.arange(12)[None].expand(B, 12) // 3
    present = torch.ones(B, 12, dtype=torch.bool)
    hr = torch.randn(N, D)
    b, t = torch.randint(0, B, (N,)), torch.randint(0, 12, (N,))
    y, x = torch.randint(0, 13, (N,)), torch.randint(0, 13, (N,))        # top-left ps4 cell
    ref = ro(lin, lr_F, season, present, hr, (b, t, y, x), hr_size=torch.full((N,), 4))
    out = ro(lin, lr_F, season, present, hr, (b, t, y, x), hr_px=(y * 4, x * 4), hr_fp=16)
    assert torch.allclose(ref, out, atol=1e-5)


def _apt_fixture(noisy_cell=(0, 0), B=2, T=6, H=16):
    """A MaskedOlmoEarthSample whose sentinel2_l2a is flat everywhere except one ps4 cell,
    which is spatially noisy AND (sample 1) also varies a lot across months."""
    import torch
    from olmoearth_pretrain.data.constants import Modality
    from olmoearth_pretrain.datatypes import MaskedOlmoEarthSample

    g = torch.Generator().manual_seed(0)
    S, C = H * 4, len(Modality.get("sentinel2_l2a").band_order)
    s2 = torch.zeros(B, S, S, T, C)
    cy, cx = noisy_cell
    s2[:, cy * 4:cy * 4 + 4, cx * 4:cx * 4 + 4] = torch.randn(B, 4, 4, T, C, generator=g)
    ms = MaskedOlmoEarthSample(timestamps=torch.zeros(B, T, 3, dtype=torch.long),
                               sentinel2_l2a=s2)
    return ms








































