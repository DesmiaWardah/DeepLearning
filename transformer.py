"""Anggota 4 - Restormer ringan (Transformer untuk restorasi citra).

Referensi: Zamir et al., "Restormer: Efficient Transformer for High-Resolution
Image Restoration", CVPR 2022. Implementasi ditulis ulang tanpa dependensi
tambahan selain PyTorch.

Kontrak data (sama dengan DnCNN / DataLoader Data Engineering):
  - input/output : tensor [B, 3, H, W], float32, rentang [0, 1], RGB
  - H, W bebas; padding ke kelipatan 8 dilakukan otomatis di dalam model.

Fungsi inference untuk evaluasi dan Streamlit:
  - load_model(ckpt_path, device)        -> (model, payload)
  - denoise_tensor(model, x, device, tile=None)
  - denoise_image(model, pil_or_np, device, tile=None) -> numpy float32 [H, W, 3]
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Loss
# --------------------------------------------------------------------------- #
class CharbonnierLoss(nn.Module):
    """L1 yang halus: sqrt((x - y)^2 + eps^2)."""

    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.mean(torch.sqrt(diff * diff + self.eps ** 2))


# --------------------------------------------------------------------------- #
# Blok penyusun Restormer
# --------------------------------------------------------------------------- #
class LayerNorm2d(nn.Module):
    """LayerNorm atas dimensi kanal untuk tensor [B, C, H, W]."""

    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.dim = dim

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (self.dim,), self.weight, self.bias, 1e-5)
        return x.permute(0, 3, 1, 2).contiguous()


class MDTA(nn.Module):
    """Multi-DConv Head Transposed Attention.

    Atensi dihitung antar-kanal (bukan antar-piksel), sehingga biaya memori
    linear terhadap jumlah piksel -> cocok untuk citra resolusi tinggi.
    """

    def __init__(self, dim: int, heads: int, bias: bool = False):
        super().__init__()
        assert dim % heads == 0, "dim harus habis dibagi heads"
        self.heads = heads
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, 1, bias=bias)
        self.qkv_dw = nn.Conv2d(dim * 3, dim * 3, 3, padding=1, groups=dim * 3, bias=bias)
        self.proj = nn.Conv2d(dim, dim, 1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = self.qkv_dw(self.qkv(x)).chunk(3, dim=1)
        q = q.reshape(b, self.heads, c // self.heads, h * w)
        k = k.reshape(b, self.heads, c // self.heads, h * w)
        v = v.reshape(b, self.heads, c // self.heads, h * w)
        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)
        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        out = (attn @ v).reshape(b, c, h, w)
        return self.proj(out)


class GDFN(nn.Module):
    """Gated-DConv Feed-Forward Network."""

    def __init__(self, dim: int, expansion: float = 2.66, bias: bool = False):
        super().__init__()
        hidden = int(dim * expansion)
        self.proj_in = nn.Conv2d(dim, hidden * 2, 1, bias=bias)
        self.dw = nn.Conv2d(hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2, bias=bias)
        self.proj_out = nn.Conv2d(hidden, dim, 1, bias=bias)

    def forward(self, x):
        x1, x2 = self.dw(self.proj_in(x)).chunk(2, dim=1)
        return self.proj_out(F.gelu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, dim, heads, expansion=2.66, bias=False):
        super().__init__()
        self.norm1 = LayerNorm2d(dim)
        self.attn = MDTA(dim, heads, bias)
        self.norm2 = LayerNorm2d(dim)
        self.ffn = GDFN(dim, expansion, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class Downsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)


class Upsample(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(dim, dim * 2, 3, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


def _stage(dim, n, heads, expansion, bias):
    return nn.Sequential(*[TransformerBlock(dim, heads, expansion, bias) for _ in range(n)])


# --------------------------------------------------------------------------- #
# Restormer
# --------------------------------------------------------------------------- #
class Restormer(nn.Module):
    """U-Net Transformer 4 level. Output = input + residual (residual learning).

    Default (dim=32, blocks=(2,3,3,4)) ~ 6,7 juta parameter, muat di GPU T4
    Colab dengan patch 256 dan batch kecil. Naikkan `dim`/`blocks` jika GPU
    memadai (versi paper: dim=48, blocks=(4,6,6,8), refinement=4).
    """

    PAD_MULTIPLE = 8  # 3x downsampling -> H, W harus kelipatan 8

    def __init__(self, in_ch=3, out_ch=3, dim=32, blocks=(2, 3, 3, 4), refinement=2,
                 heads=(1, 2, 4, 8), expansion=2.66, bias=False):
        super().__init__()
        self.embed = nn.Conv2d(in_ch, dim, 3, padding=1, bias=bias)

        self.enc1 = _stage(dim, blocks[0], heads[0], expansion, bias)
        self.down1 = Downsample(dim)
        self.enc2 = _stage(dim * 2, blocks[1], heads[1], expansion, bias)
        self.down2 = Downsample(dim * 2)
        self.enc3 = _stage(dim * 4, blocks[2], heads[2], expansion, bias)
        self.down3 = Downsample(dim * 4)
        self.latent = _stage(dim * 8, blocks[3], heads[3], expansion, bias)

        self.up3 = Upsample(dim * 8)
        self.reduce3 = nn.Conv2d(dim * 8, dim * 4, 1, bias=bias)
        self.dec3 = _stage(dim * 4, blocks[2], heads[2], expansion, bias)

        self.up2 = Upsample(dim * 4)
        self.reduce2 = nn.Conv2d(dim * 4, dim * 2, 1, bias=bias)
        self.dec2 = _stage(dim * 2, blocks[1], heads[1], expansion, bias)

        self.up1 = Upsample(dim * 2)
        self.dec1 = _stage(dim * 2, blocks[0], heads[0], expansion, bias)  # concat -> 2*dim

        self.refine = _stage(dim * 2, refinement, heads[0], expansion, bias)
        self.out = nn.Conv2d(dim * 2, out_ch, 3, padding=1, bias=bias)

    def _forward(self, x):
        e1 = self.enc1(self.embed(x))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))
        z = self.latent(self.down3(e3))

        d3 = self.dec3(self.reduce3(torch.cat([self.up3(z), e3], 1)))
        d2 = self.dec2(self.reduce2(torch.cat([self.up2(d3), e2], 1)))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(self.refine(d1)) + x

    def forward(self, x):
        h, w = x.shape[-2:]
        m = self.PAD_MULTIPLE
        ph, pw = (m - h % m) % m, (m - w % m) % m
        if ph or pw:
            mode = "reflect" if (ph < h and pw < w) else "replicate"
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        y = self._forward(x)
        return y[..., :h, :w]


MODEL_KWARGS_DEFAULT = dict(dim=32, blocks=(2, 3, 3, 4), refinement=2)


def build_model(**kwargs):
    cfg = dict(MODEL_KWARGS_DEFAULT)
    cfg.update(kwargs)
    return Restormer(**cfg)


def count_parameters(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def load_model(ckpt_path, device="cpu"):
    """Muat checkpoint format tim: dict(model, model_kwargs, state_dict, ...)."""
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    kwargs = payload.get("model_kwargs", MODEL_KWARGS_DEFAULT)
    kwargs = {k: (tuple(v) if isinstance(v, list) else v) for k, v in kwargs.items()}
    model = Restormer(**kwargs)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    return model, payload


@torch.inference_mode()
def denoise_tensor(model, x, device="cpu", tile=None, overlap=32):
    """x: [B, 3, H, W] di [0, 1]. tile=None -> seluruh citra sekaligus.

    Untuk citra besar (mis. 4K SIDD) pakai tile=512 agar tidak OOM.
    """
    model.eval()
    x = x.to(device)
    if tile is None or max(x.shape[-2:]) <= tile:
        return model(x).clamp(0, 1).cpu()

    b, c, h, w = x.shape
    out = torch.zeros_like(x)
    step = tile - 2 * overlap
    for top in range(0, h, step):
        for left in range(0, w, step):
            t0, l0 = max(top - overlap, 0), max(left - overlap, 0)
            t1, l1 = min(top + step + overlap, h), min(left + step + overlap, w)
            pred = model(x[..., t0:t1, l0:l1])
            it, il = top - t0, left - l0
            ih, iw = min(step, h - top), min(step, w - left)
            out[..., top:top + ih, left:left + iw] = pred[..., it:it + ih, il:il + iw]
    return out.clamp(0, 1).cpu()


def denoise_image(model, image, device="cpu", tile=None):
    """image: PIL.Image atau numpy [H, W, 3] (uint8 atau float 0-1).
    Return numpy float32 [H, W, 3] di [0, 1]."""
    if hasattr(image, "convert"):
        arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    else:
        arr = np.asarray(image)
        arr = arr.astype(np.float32) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float32)
    x = torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))[None]
    y = denoise_tensor(model, x, device=device, tile=tile)[0]
    return y.numpy().transpose(1, 2, 0)