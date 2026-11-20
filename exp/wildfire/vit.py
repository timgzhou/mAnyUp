"""Fixed-resolution space-time ViT for DailyWildfireCAN, trained from scratch.

Each input day's 50 channels -> p x p patch tokens (one shared conv embedding), learned 2D
position + input-step embeddings, joint attention over all T x N tokens, and a linear head on
the last day's tokens to p x p logits each (pixel shuffle back to 256 x 256).
Token count per sample: T * (256 / p)^2 (p 16: 768, p 8: 3,072, p 4: 12,288 at T = 3).

head (the go/no-go ViTs, head="linear", stayed below the dilation heuristic: the next-day burn hugs the
current fire front, which a p x p linear head has to re-draw from tokens):
  linear  as above
  mask    linear head + a full-res conv branch on the last day's fire state (burned so far, arrival, burned
          on the last day), added to the logits; last conv zero-init, so training starts at the plain ViT
  conv    conv decoder: tokens -> 1x1 conv -> bilinear up to full res, concat the same fire state, 3 x 3 convs
"""
import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        h = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, h), nn.GELU(), nn.Linear(h, dim))

    def forward(self, x):
        B, N, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)
        x = x + self.proj(a)
        return x + self.mlp(self.n2(x))


def fire_state(x):
    """x (B, T, C, H, W) -> (B, 3, H, W): last day's burned so far, arrival, burned on the last day."""
    b = x[:, -1, -2:]
    new = x[:, -1, -2:-1] - (x[:, -2, -2:-1] if x.shape[1] > 1 else 0)
    return torch.cat([b, new], 1)


class FireViT(nn.Module):
    def __init__(self, patch=16, dim=192, depth=12, heads=3, in_ch=50, T=3, size=256, head="linear"):
        super().__init__()
        self.head_kind = head
        self.p, self.g, self.T = patch, size // patch, T
        self.embed = nn.Conv2d(in_ch, dim, patch, stride=patch)
        self.pos = nn.Parameter(torch.zeros(1, 1, self.g * self.g, dim))
        self.step = nn.Parameter(torch.zeros(1, T, 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.step, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        if head in ("linear", "mask"):
            self.head = nn.Linear(dim, patch * patch)
        if head == "mask":
            self.fire = nn.Sequential(nn.Conv2d(3, 16, 5, padding=2), nn.GELU(), nn.Conv2d(16, 16, 5, padding=2),
                                      nn.GELU(), nn.Conv2d(16, 1, 3, padding=1))
        if head == "conv":
            self.proj = nn.Conv2d(dim, 64, 1)
            self.dec = nn.Sequential(nn.Conv2d(64 + 3, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, 32, 3, padding=1),
                                     nn.GELU(), nn.Conv2d(32, 1, 3, padding=1))
        self.apply(self._init)
        if head == "mask":
            nn.init.zeros_(self.fire[-1].weight); nn.init.zeros_(self.fire[-1].bias)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):                        # x (B, T, C, H, W) -> logits (B, 1, H, W)
        B, T = x.shape[:2]
        tok = self.embed(x.flatten(0, 1)).flatten(2).transpose(1, 2)        # (B T, N, D)
        tok = tok.view(B, T, -1, tok.shape[-1]) + self.pos + self.step[:, :T]
        z = tok.flatten(1, 2)
        for b in self.blocks:
            z = b(z)
        z = self.norm(z).view(B, T, -1, z.shape[-1])[:, -1]                  # last input day
        if self.head_kind == "conv":
            f = self.proj(z.transpose(1, 2).reshape(B, -1, self.g, self.g))
            f = F.interpolate(f, scale_factor=self.p, mode="bilinear", align_corners=False)
            return self.dec(torch.cat([f, fire_state(x).to(f.dtype)], 1))
        out = self.head(z).transpose(1, 2).reshape(B, self.p * self.p, self.g, self.g)
        out = F.pixel_shuffle(out, self.p)
        if self.head_kind == "mask":
            out = out + self.fire(fire_state(x).to(out.dtype))
        return out
