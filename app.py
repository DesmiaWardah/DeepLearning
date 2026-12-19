"""Dashboard Kelompok 3. Hasil referensi tetap tersedia tanpa checkpoint."""

import io
import json
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import torch
from models import (
    load_cnn,
    methods,
    metrics,
    prepare_pair,
    picture,
    timed_prediction,
    perceptual_model,
    perceptual_score,
)

st.set_page_config(page_title="Restorasi citra · Kelompok 3", layout="wide")
root = Path(__file__).resolve().parent
fresh = (root / "ringkasan.csv").is_file()
df = pd.read_csv(root / ("ringkasan.csv" if fresh else "referensi.csv")).set_index(
    "method"
)
ds, split = df.iloc[0][["dataset", "split"]]
run = (
    json.loads((root / "run.json").read_text())
    if fresh and (root / "run.json").exists()
    else {}
)
st.markdown(
    """<style>
.block-container{max-width:1220px;padding-top:3.5rem}
[data-testid=stMetric]{border:1px solid #849a9e55;border-radius:14px;padding:1rem}
[data-testid=stMetricValue]{font-variant-numeric:tabular-nums}
.intro{background:#0c343c;color:#f5fbf9;padding:26px 32px;border-radius:18px;margin-bottom:18px}
.intro strong{color:#90e7c4;font-size:12px;letter-spacing:2px}
.intro h1{color:white;font-size:clamp(26px,4vw,40px);padding:8px 0}
.intro p{margin:0;color:#d1e4e6}
</style><div class="intro"><strong>KELOMPOK 03　 /　 DEEP LEARNING</strong>
<h1>Restorasi citra</h1><p>Bandingkan kualitas gambar, periksa galat, dan uji model dengan foto sendiri.</p></div>""",
    unsafe_allow_html=True,
)
report, demo, info = st.tabs(["Hasil evaluasi", "Coba gambar", "Metode & sumber"])


@st.cache_resource
def installed(stamp, device):
    return methods(root, device)


@st.cache_resource
def lpips_net(device):
    return perceptual_model(device)


with report:
    st.subheader(f"{ds}  ·  {'Validasi' if split == 'val' else 'Test'}")
    if fresh:
        st.caption(
            f"{int(df.iloc[0]['n'])} pasangan  ·  {run.get('run', 'Evaluasi lokal')}  ·  Epoch DnCNN {run.get('epoch', '—')}"
        )
    else:
        st.caption(
            "Referensi tim  ·  Colab bagian 11.2  ·  Epoch 20  ·  14 Desember 2026  ·  Belum dihitung ulang"
        )
    model = st.selectbox(
        "Bandingkan terhadap input", [k for k in df.index if k != "Input"]
    )
    for col, k, unit in zip(st.columns(3), ["psnr", "ssim", "l1"], [" dB", "", ""]):
        a, b = df.loc[model, k], df.loc["Input", k]
        col.metric(
            k.upper(),
            f"{a:.4f}{unit}",
            f"{a - b:+.6f} vs input",
            delta_color="inverse" if k == "l1" else "normal",
        )
    st.markdown("#### Perbandingan metode")
    cols = [k for k in ["psnr", "ssim", "l1", "lpips", "ms", "parameter"] if k in df]
    st.dataframe(
        df[cols].rename(
            columns={
                "psnr": "PSNR (dB) ↑",
                "ssim": "SSIM ↑",
                "l1": "L1 ↓",
                "lpips": "LPIPS ↓",
                "ms": "Waktu (ms)",
                "parameter": "Parameter",
            }
        )
    )
    st.caption("↑ Lebih tinggi lebih baik　 ·　 ↓ Lebih rendah lebih baik")
    if split == "val":
        st.caption(
            "Checkpoint dipilih pada data validasi. Performa pada test independen belum dapat disimpulkan dari tabel ini."
        )
    if "Restormer" in df.index:
        st.caption(
            "Perbandingan utama memakai DnCNN dan Restormer. Baris ablasi menggunakan anggaran 10 epoch tersendiri."
        )
        if fresh:
            for item in json.loads((root / "tambahan.json").read_text()):
                if item["kind"] == "main":
                    st.caption(
                        f"Restormer · epoch terbaik {item['epoch']} · "
                        + (
                            "Riwayat 20 epoch diperiksa"
                            if item["history_checked"]
                            else "Ekspor 8.1 tanpa verifikasi riwayat"
                        )
                    )
    if fresh and (root / "ablasi.csv").exists():
        with st.expander("Ablasi Restormer · 10 epoch per varian"):
            st.caption(
                "Bandingkan dengan L1 patch 256. Semua varian memakai area evaluasi yang sama."
            )
            st.dataframe(pd.read_csv(root / "ablasi.csv").set_index("method"))
            st.download_button(
                "Unduh tabel ablasi",
                (root / "ablasi.csv").read_bytes(),
                "ablasi.csv",
                "text/csv",
            )
    if "Restormer" not in df.index:
        st.info(
            "Perbandingan saat ini mencakup input dan DnCNN. Model utama anggota 4 belum masuk evaluasi ini."
        )
    st.download_button("Unduh tabel CSV", df.to_csv(), "ringkasan.csv", "text/csv")
    if fresh:
        st.markdown("#### Hasil pada pasangan yang sama")
        st.image(str(root / "contoh.png"))
        j = list(df.index).index(model)
        st.markdown("#### Perubahan PSNR terendah")
        st.image(str(root / f"galat_{j}.png"))
        st.caption(
            "Warna lebih terang menunjukkan galat absolut lebih besar. Kedua peta memakai skala yang sama dan jenuh pada 0,25. Delta positif masih menunjukkan perbaikan."
        )
        st.dataframe(pd.read_csv(root / f"kasus_{j}.csv").drop(columns=["image"]))
        with st.expander("Grafik semua metode"):
            st.image(str(root / "metrik.png"))

with info:
    st.subheader("Cara membaca hasil")
    st.markdown("""**PSNR** mengukur rasio nilai puncak terhadap galat kuadrat. **SSIM** mengukur kemiripan struktur. **L1** merangkum selisih absolut pada piksel RGB berskala 0–1.

**SIDD** memakai crop tengah 256 × 256. **LOL** memakai citra utuh. Angka tiap metode adalah rata-rata per pasangan. Pencahayaan dan pengurangan noise dinilai terpisah.

**DnCNN** menggunakan sembilan lapisan konvolusi dan 32 filter tersembunyi. Model mengestimasi noise lalu mengurangkannya dari input. Prediksi dibatasi ke rentang 0–1.

**Restormer** memakai modul asli anggota 4. Padding otomatis ke kelipatan 8 dilakukan di dalam model. Patch training 128 pada ablasi tidak mengubah crop validasi SIDD 256.

**Waktu** mencakup pemindahan tensor, padding bila diperlukan, prediksi, validasi output dan pengembalian ke CPU. Pemanasan awal dan perhitungan metrik dikecualikan. Bandingkan pada perangkat dan resolusi yang sama.

[Notebook sumber kelompok](https://colab.research.google.com/drive/1l7kGzeK-b9Mt6sYED3zXP6maawF7HF42#scrollTo=CTBI0z257xPH)""")
    if fresh:
        st.write("Perangkat evaluasi", df.iloc[0]["device"])
    st.caption(
        "Tab Coba gambar menghitung skor satu pasangan. Mengunggah gambar atau checkpoint tidak mengubah tabel evaluasi."
    )

with demo:
    st.subheader("Uji citra")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    available = next(
        (
            p
            for p in [
                root / "best.pth",
                root / "checkpoints/best.pth",
                root / "checkpoints/dncnn_best.pth",
            ]
            if p.exists()
        ),
        None,
    )
    with st.expander("Bobot DnCNN tim", expanded=available is None):
        ck = st.file_uploader(
            "Pilih best.pth dari training penuh anggota 3", type=["pth"], key="ck"
        )
        st.caption(
            "Gunakan hanya bobot tepercaya. Bobot unggahan berlaku untuk demo DnCNN di sesi ini."
        )
    try:
        if ck is not None:
            if ck.size > 8 * 1024**2:
                raise ValueError("Ukuran checkpoint DnCNN melebihi 8 MB.")
            net, meta = load_cnn(io.BytesIO(ck.getvalue()), device)
            nets = {"DnCNN": (net, 1)}
        elif available is not None:
            if available.parent == root:
                nets, meta = installed(
                    tuple(
                        (p.name, p.stat().st_mtime_ns)
                        for p in sorted(root.glob("*"))
                        if p.suffix in (".pth", ".pt", ".json")
                    ),
                    device,
                )
            else:
                net, meta = load_cnn(available, device)
                nets = {"DnCNN": (net, 1)}
        else:
            st.info(
                "Unggah best.pth untuk memulai inferensi. Tabel referensi bisa dibaca tanpa bobot."
            )
            st.stop()
        st.caption(
            f"{meta['dataset']}  ·  DnCNN epoch {meta['epoch']}  ·  {device.upper()}"
        )
        selected = st.multiselect(
            "Model yang diuji", list(nets), default=list(nets)[:2]
        )
        use_sample = (root / "input_demo.png").exists() and st.checkbox(
            "Pakai pasangan pertama dari evaluasi", value=True
        )
        if use_sample:
            src, gt = root / "input_demo.png", root / "acuan_demo.png"
        else:
            left, right = st.columns(2)
            src = left.file_uploader(
                "Foto masukan", type=["png", "jpg", "jpeg"], key="src"
            )
            gt = right.file_uploader(
                "Foto acuan (opsional)", type=["png", "jpg", "jpeg"], key="gt"
            )
        center = meta["dataset"] == "SIDD" and st.checkbox(
            "Crop tengah 256 × 256 seperti validasi SIDD", value=bool(use_sample)
        )
        limit = (
            1024
            if center
            else st.select_slider(
                "Batas sisi terpanjang (px)", [256, 512, 768, 1024], value=512
            )
        )
        st.caption(
            "Gambar besar diperkecil proporsional saat crop tidak aktif. Skor demo berlaku untuk resolusi yang diproses."
        )
        lp = st.checkbox(
            "Tambahkan LPIPS (perlu paket lpips dan bobot AlexNet)", value=False
        )
        if not src or not selected:
            st.stop()
        x, y = prepare_pair(src, gt, limit, center)
        st.caption(f"Ukuran proses {x.shape[2]} × {x.shape[1]} piksel")
        if not st.button("Jalankan restorasi", type="primary"):
            st.image(picture(x), caption="Pratinjau input", width=min(440, x.shape[-1]))
            st.stop()
        images = {"Input": x}
        times = {}
        with st.spinner("Memproses citra…"):
            for k in selected:
                images[k], times[k] = timed_prediction(
                    nets[k][0], x, device, nets[k][1]
                )
        if y is not None:
            images["Acuan"] = y
        for i, (k, v) in enumerate(images.items()):
            if i % 3 == 0:
                grid = st.columns(min(len(images) - i, 3))
            box = grid[i % 3]
            im = picture(v)
            box.image(im, caption=k)
            if k in times:
                box.caption(f"{times[k]:.2f} ms")
                buf = io.BytesIO()
                im.save(buf, format="PNG")
                box.download_button(
                    "Unduh PNG",
                    buf.getvalue(),
                    f"hasil_{i}.png",
                    "image/png",
                    key=f"png{i}",
                    on_click="ignore",
                )
        if y is None:
            st.info("Tambahkan foto acuan yang sejajar untuk melihat skor kualitas.")
        else:
            scores = {k: metrics(v, y) for k, v in images.items() if k != "Acuan"}
            if lp:
                try:
                    extra = {
                        k: perceptual_score(lpips_net(device), images[k], y, device)
                        for k in scores
                    }
                    for k in scores:
                        scores[k]["lpips"] = extra[k]
                except Exception as err:
                    st.warning(
                        f"LPIPS belum tersedia. Metrik utama tetap dihitung. {err}"
                    )
            table = pd.DataFrame(scores).T
            table["ms"] = pd.Series(times)
            st.dataframe(table)
            st.download_button(
                "Unduh skor gambar",
                table.to_csv(),
                "skor_demo.csv",
                "text/csv",
                on_click="ignore",
            )
            with st.expander("Peta galat absolut"):
                st.caption(
                    "Putih menunjukkan galat rata-rata RGB sebesar 0,25 atau lebih."
                )
                for k in scores:
                    st.image(
                        np.clip((images[k] - y).abs().mean(0).numpy() * 4, 0, 1),
                        caption=k,
                    )
    except Exception as exc:
        st.error(f"Periksa berkas, resolusi, atau format bobot. {exc}")
