"""Baca hasil anggota 4 dari Drive. Tidak menulis ke folder training."""

import csv
import json
import shutil
import math
import importlib.util
from pathlib import Path
import torch

VARIANTS = {
    "main": ("Restormer", "l1", 256, 20),
    "abl_base_l1_p256": ("Ablasi L1 256", "l1", 256, 10),
    "abl_charbonnier_p256": ("Ablasi Charb 256", "charbonnier", 256, 10),
    "abl_l1_p128": ("Ablasi L1 128", "l1", 128, 10),
}


def check(path, ds, kind):
    p = torch.load(path, map_location="cpu", weights_only=True)
    name, loss, patch, epochs = VARIANTS[kind]
    expected = dict(
        model="restormer",
        dataset=ds,
        loss=loss,
        patch=patch,
        eval_patch=256,
        demo=False,
    )
    if (
        any(p.get(k) != v for k, v in expected.items())
        or not 1 <= int(p["epoch"]) <= epochs
        or not math.isfinite(float(p["val_psnr"]))
    ):
        raise ValueError(f"Metadata {name} tidak sesuai protokol tim.")
    if not p["state_dict"] or not isinstance(p["model_kwargs"], dict):
        raise ValueError("Bobot atau konfigurasi model kosong.")
    return p


def complete(run, ds, kind):
    name, loss, patch, n = VARIANTS[kind]
    cfg = json.loads((run / "config.json").read_text())
    with (run / "history.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if (
        cfg["smoke_test"]
        or cfg["epochs"] != n
        or cfg["dataset"] != ds
        or cfg["loss"] != loss
        or cfg["patch"] != patch
        or [int(r["epoch"]) for r in rows] != list(range(1, n + 1))
    ):
        raise ValueError(f"Riwayat {name} belum lengkap atau konfigurasi berbeda.")
    ck = check(run / "best.pth", ds, kind)
    best = max(rows, key=lambda r: float(r["val_psnr"]))
    if ck["epoch"] != int(best["epoch"]) or not math.isclose(
        float(ck["val_psnr"]), float(best["val_psnr"]), abs_tol=1e-5
    ):
        raise ValueError("best.pth belum cocok dengan history.csv")
    return ck


def collect(base, out, ds, include_ablation=True, main_dir=None, source=None):
    base, out = Path(base), Path(out)
    result = []
    folder = base / "hasil_training_vit"
    src = Path(source) if source else base / "models/transformer.py"
    if not src.is_file():
        print("CNN saja. Modul anggota 4 belum ditemukan di", src)
        return result
    for kind, (name, loss, patch, n) in VARIANTS.items():
        if kind != "main" and not include_ablation:
            continue
        options = sorted(
            folder.glob(f"{ds.lower()}_vit_{kind}_{loss}_p{patch}_full_*"), reverse=True
        )
        if main_dir and kind == "main":
            options = [Path(main_dir)]
        chosen = None
        for run in options:
            try:
                ck = complete(run, ds, kind)
                chosen = run / "best.pth"
                break
            except Exception as err:
                print("Dilewati", run.name, err)
        if not chosen and kind == "main" and not options:
            exported = base / "checkpoints/transformer_denoiser.pth"
            if exported.exists():
                try:
                    ck = check(exported, ds, kind)
                    chosen = exported
                    print(
                        "Memakai ekspor sel 8.1. Riwayat 20 epoch tidak tersedia untuk diperiksa."
                    )
                except Exception as err:
                    print("Ekspor dilewati", err)
        if not chosen:
            print(name, "belum tersedia atau belum lengkap.")
            continue
        filename = f"{kind}.pth"
        shutil.copy2(chosen, out / filename)
        result.append(
            dict(
                name=name,
                dataset=ds,
                file=filename,
                kind=kind,
                multiple=1,
                epoch=int(ck["epoch"]),
                val_psnr=float(ck["val_psnr"]),
                loss=loss,
                patch=patch,
                run=chosen.parent.name,
                history_checked=chosen.name == "best.pth",
            )
        )
        print(name, chosen.parent.name, "epoch terbaik", ck["epoch"])
    if result:
        shutil.copy2(src, out / "transformer.py")
    return result


def load_restorer(root, item, device):
    # Gunakan modul yang ditulis anggota 4 pada sel 2.2, tanpa mengimpor paket models lain.
    path = Path(root) / "transformer.py"
    spec = importlib.util.spec_from_file_location("transformer_tim4", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    ck = check(Path(root) / item["file"], item["dataset"], item["kind"])
    net = module.build_model(**ck["model_kwargs"])
    net.load_state_dict(ck["state_dict"], strict=True)
    return net.to(device).eval()
