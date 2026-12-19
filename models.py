from pathlib import Path
import json
import numpy as np
from PIL import Image
import torch
from torch import nn
from skimage.metrics import structural_similarity


class DnCNN(nn.Module):
    def __init__(self, width=32, depth=9):
        super().__init__()
        layers = [nn.Conv2d(3, width, 3, padding=1), nn.ReLU()]
        for _ in range(depth - 2):
            layers += [
                nn.Conv2d(width, width, 3, padding=1, bias=False),
                nn.BatchNorm2d(width),
                nn.ReLU(),
            ]
        self.body = nn.Sequential(*layers, nn.Conv2d(width, 3, 3, padding=1))

    def forward(self, x):
        return x - self.body(x)


def load_cnn(path, device):
    c = torch.load(path, map_location="cpu", weights_only=True)
    if c["model"] != "dncnn" or c["dataset"] not in ("SIDD", "LOL") or c["demo"]:
        raise ValueError("Pilih best.pth DnCNN dari training penuh SIDD atau LOL.")
    if c["model_kwargs"] != {"width": 32, "depth": 9} or c["eval_patch"] != 256:
        raise ValueError("Diperlukan checkpoint tim 9 layer, 32 filter dan patch 256.")
    model = DnCNN(**c["model_kwargs"])
    model.load_state_dict(c.pop("state_dict"), strict=True)
    return model.eval().to(device), c


def rgb(im):
    return (
        torch.from_numpy(np.array(im.convert("RGB")))
        .permute(2, 0, 1)
        .float()
        .div(255)
        .contiguous()
    )


def picture(t):
    return Image.fromarray(
        t.detach().cpu().clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    )


def metrics(p, t):
    a, b = [v.detach().cpu().numpy().transpose(1, 2, 0) for v in (p.clamp(0, 1), t)]
    if a.shape != b.shape or min(a.shape[:2]) < 3:
        raise ValueError("Ukuran pasangan harus identik, minimal 3 × 3.")
    mse = float(np.mean((a.astype(np.float64) - b) ** 2))
    win = min(7, *a.shape[:2])
    return dict(
        psnr=float(-10 * np.log10(mse)) if mse else float("inf"),
        ssim=float(
            structural_similarity(
                b, a, data_range=1.0, channel_axis=-1, win_size=win - (win % 2 == 0)
            )
        ),
        l1=float(np.mean(np.abs(a - b))),
    )


@torch.inference_mode()
def predict(model, x, device, multiple=1):
    h, w = x.shape[-2:]
    pad = (0, (-w) % multiple, 0, (-h) % multiple)
    z = x.unsqueeze(0).to(device)
    if any(pad):
        z = nn.functional.pad(z, pad, mode="reflect")
    y = model(z)
    if (
        not isinstance(y, torch.Tensor)
        or y.shape != z.shape
        or not torch.isfinite(y).all()
    ):
        raise ValueError("Output harus tensor RGB berukuran sama dan bernilai hingga.")
    return y[0, :, :h, :w].clamp(0, 1).cpu()


def methods(folder, device):
    root = Path(folder)
    cnn, c = load_cnn(root / "best.pth", device)
    models = {"DnCNN": (cnn, 1)}
    for item in (
        json.loads((root / "tambahan.json").read_text())
        if (root / "tambahan.json").exists()
        else []
    ):
        name = item["name"]
        if (
            not name.strip()
            or name in (*models, "Input", "Ground truth", "Acuan")
            or item["dataset"] != c["dataset"]
            or int(item["multiple"]) < 1
        ):
            raise ValueError("Cek nama, dataset dan kelipatan model tambahan.")
        from restormer_tim import load_restorer

        models[name] = (load_restorer(root, item, device), 1)
    return models, c


def prepare_pair(source, target=None, limit=1024, center=False):
    """Gunakan transformasi spasial yang identik untuk kedua citra demo."""
    from PIL import ImageOps

    pair = []
    for stream in (source, target):
        if stream is None:
            continue
        with Image.open(stream) as im:
            if im.format not in ("JPEG", "PNG") or im.width * im.height > 24000000:
                raise ValueError("Gunakan PNG atau JPEG maksimal 24 megapiksel.")
            pair.append(ImageOps.exif_transpose(im).convert("RGB"))
    w, h = pair[0].size
    if min(w, h) < 3 or any(im.size != (w, h) for im in pair):
        raise ValueError("Dimensi input dan acuan harus sama dan minimal 3 × 3 piksel.")
    if center:
        if min(w, h) < 256:
            raise ValueError("Crop tengah memerlukan minimal 256 × 256 piksel.")
        a, b = (w - 256) // 2, (h - 256) // 2
        pair = [im.crop((a, b, a + 256, b + 256)) for im in pair]
    elif max(w, h) > limit:
        for im in pair:
            im.thumbnail((limit, limit), Image.Resampling.LANCZOS)
    if min(pair[0].size) < 3:
        raise ValueError("Rasio dimensi terlalu ekstrem.")
    return rgb(pair[0]), rgb(pair[1]) if len(pair) > 1 else None


def timed_prediction(model, x, device, multiple, warmup=True):
    import time

    if warmup:
        predict(model, x, device, multiple)

    def sync():
        if torch.device(device).type == "cuda":
            torch.cuda.synchronize(device)

    sync()
    start = time.perf_counter()
    result = predict(model, x, device, multiple)
    sync()
    return result, 1000 * (time.perf_counter() - start)


def perceptual_model(device):
    import lpips

    return lpips.LPIPS(net="alex").to(device).eval()


@torch.inference_mode()
def perceptual_score(net, x, y, device):
    if min(x.shape[-2:]) < 64:
        raise ValueError("LPIPS memerlukan sisi minimal 64 piksel pada aplikasi ini.")
    return float(net(x[None].to(device), y[None].to(device), normalize=True).item())
