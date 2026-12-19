LANGKAH DEPLOY (Streamlit Community Cloud)
1. Salin ke folder ini:
   - best.pth  = checkpoint DnCNN (dari hasil_training_cnn/<run>/best.pth)
   - main.pth  = checkpoint Restormer (best.pth atau last.pth dari run Restormer, ganti namanya jadi main.pth)
2. Buka tambahan.json: sesuaikan "epoch" dan "val_psnr" dengan checkpoint yang kalian upload
   (best.pth = epoch 4, 36.975; last.pth = epoch 5, 36.715). Isi "run" dengan nama folder run.
   Jika Restormer tidak ingin ditampilkan, hapus file tambahan.json dan main.pth.
3. Buat repo GitHub PUBLIK, upload seluruh isi folder ini (app.py di root repo).
4. share.streamlit.io -> login GitHub -> New app -> pilih repo, branch, file utama app.py -> Deploy.
Catatan: server gratis hanya CPU, jadi inferensi Restormer lambat untuk gambar besar.
