# YOLO Parallel Webcam Detection

Program deteksi objek real-time (YOLO26n, Ultralytics) dari webcam laptop yang
berjalan di GPU NVIDIA. Dibuat untuk mengeksplorasi pemrograman paralel pada
computer vision.

## Konsep paralel
- **Data parallelism di GPU**: inference YOLO dijalankan oleh ribuan core CUDA.
- **Producer-consumer multi-thread**: thread capture, thread inference, dan
  thread tampilan berjalan bersamaan, dihubungkan antrean frame.
- **Multi-worker**: `--workers N` untuk beberapa thread inference.
- **Batch inference**: `--batch N` memproses beberapa frame dalam satu panggilan GPU.

## Instalasi
python -m venv yolo-env
# aktifkan venv, lalu pasang PyTorch versi CUDA dari pytorch.org
pip install ultralytics opencv-python nvidia-ml-py

## Menjalankan
python yolo_parallel.py
python yolo_parallel.py --workers 2
python yolo_parallel.py --batch 4 --batch-wait 30 --queue 8 --duration 30 --log b4.csv

Tombol: `q` keluar, `+`/`-` ubah skip, `]`/`[` ubah batas FPS.

## Ringkasan hasil (RTX 3050 6GB Laptop)
- Semua konfigurasi mencapai ~30 FPS (dibatasi kamera 30 FPS).
- Batch 4 menurunkan biaya per frame dari ~27 ms menjadi ~14 ms.
- GPU hanya terpakai sekitar 23-30%.