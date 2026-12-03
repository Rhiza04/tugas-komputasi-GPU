import sys
print(sys.executable)

import os
os.environ["OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS"] = "0"   # harus sebelum import cv2

import argparse, csv, threading, queue, time
import numpy as np
import cv2, torch
from ultralytics import YOLO

try:                                  # opsional: pantau utilisasi GPU
    import pynvml
    pynvml.nvmlInit()
    gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    gpu_handle = None

# ---------------- Parameter yang bisa diulik ----------------
p = argparse.ArgumentParser()
p.add_argument("--model", default="yolo26n.pt")
p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--conf", type=float, default=0.4)
p.add_argument("--workers", type=int, default=1)       # jumlah thread inference (frame-level parallel)
p.add_argument("--batch", type=int, default=1)         # jumlah frame per panggilan GPU (batch parallel)
p.add_argument("--batch-wait", type=float, default=0)  # ms menunggu agar batch terisi (0 = tidak menunggu)
p.add_argument("--skip", type=int, default=1)          # kirim 1 dari tiap N frame ke YOLO
p.add_argument("--max-fps", type=float, default=0)     # batas panggilan inference per detik per worker (0 = bebas)
p.add_argument("--queue", type=int, default=2)         # ukuran antrean frame (otomatis minimal = batch)
p.add_argument("--mem-frac", type=float, default=0)    # batas VRAM proses ini (0 = bebas)
p.add_argument("--cpu-threads", type=int, default=0)   # thread CPU untuk pre/post-processing
p.add_argument("--no-half", action="store_true")       # matikan FP16
p.add_argument("--cpu", action="store_true")           # paksa CPU (untuk pembanding)
p.add_argument("--cam", type=int, default=0)                                    # index kamera
p.add_argument("--backend", default="msmf", choices=["msmf", "dshow", "any"])   # backend kamera
p.add_argument("--log", default="")                    # simpan statistik per detik ke file CSV
p.add_argument("--duration", type=float, default=0)    # berhenti otomatis setelah N detik (0 = manual)
args = p.parse_args()
args.batch = max(1, args.batch)

device = "cpu" if (args.cpu or not torch.cuda.is_available()) else 0
half = device != "cpu" and not args.no_half
cfg = {"skip": max(1, args.skip), "max_fps": args.max_fps}   # bisa diubah saat program jalan

# ---------------- State bersama antar thread ----------------
stop = threading.Event()
lock = threading.Lock()
state = {"frame": None, "dets": [], "dets_id": -1}
counter = {"n": 0, "batches": 0}                     # n = jumlah frame diproses, batches = jumlah panggilan GPU
stats = {"cap_fps": 0.0, "lat_ms": 0.0, "dropped": 0}
frame_q = queue.Queue(maxsize=max(args.queue, args.batch))


def capture_loop():
    """Producer: baca webcam terus-menerus, kirim sebagian frame ke antrean."""
    be = {"msmf": cv2.CAP_MSMF, "dshow": cv2.CAP_DSHOW, "any": cv2.CAP_ANY}[args.backend]
    cap = cv2.VideoCapture(args.cam, be)
    if not cap.isOpened():
        print(f"Webcam gagal dibuka (cam={args.cam}, backend={args.backend}). "
              "Coba --cam 1 atau --backend any.")
        stop.set()
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    n, cnt, t0 = 0, 0, time.time()
    while not stop.is_set():
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
        with lock:
            state["frame"] = frame
        if n % cfg["skip"] == 0:
            try:
                frame_q.put_nowait((n, frame))
            except queue.Full:
                stats["dropped"] += 1      # GPU belum sanggup -> frame dibuang (latensi tetap rendah)
        cnt += 1
        if time.time() - t0 >= 1:
            stats["cap_fps"], cnt, t0 = cnt / (time.time() - t0), 0, time.time()
    cap.release()
    stop.set()


def infer_loop(wid):
    """Consumer: tiap worker punya model sendiri (objek YOLO tidak thread-safe).
    Tiap iterasi mengambil sampai `--batch` frame dari antrean lalu memprosesnya
    dalam SATU panggilan GPU (batch inference)."""
    model = YOLO(args.model)
    dummy = np.zeros((args.imgsz, args.imgsz, 3), np.uint8)
    model.predict([dummy] * args.batch, device=device, half=half,
                  imgsz=args.imgsz, verbose=False)               # warm-up (bentuk batch yang sama)

    while not stop.is_set():
        try:
            batch = [frame_q.get(timeout=0.1)]                   # tunggu minimal 1 frame
        except queue.Empty:
            continue

        # isi batch dengan frame tambahan (opsional menunggu sampai --batch-wait ms)
        deadline = time.time() + args.batch_wait / 1000.0
        while len(batch) < args.batch:
            remaining = deadline - time.time()
            try:
                if remaining > 0:
                    batch.append(frame_q.get(timeout=remaining))
                else:
                    batch.append(frame_q.get_nowait())
            except queue.Empty:
                break

        ids = [b[0] for b in batch]
        frames = [b[1] for b in batch]

        t = time.time()
        results = model.predict(frames, device=device, half=half, imgsz=args.imgsz,
                                conf=args.conf, batch=len(frames), verbose=False)
        r, fid = results[-1], ids[-1]                            # tampilkan hasil frame TERBARU di batch
        dets = [(*map(int, b.xyxy[0].tolist()),
                 f"{model.names[int(b.cls)]} {float(b.conf):.2f}") for b in r.boxes]

        with lock:
            if fid > state["dets_id"]:                           # abaikan hasil yang lebih tua
                state["dets"], state["dets_id"] = dets, fid
            counter["n"] += len(batch)
            counter["batches"] += 1
        stats["lat_ms"] = (time.time() - t) * 1000               # waktu 1 panggilan GPU (1 batch)

        if cfg["max_fps"] > 0:                                   # throttle -> GPU tidak dipakai penuh
            wait = 1.0 / cfg["max_fps"] - (time.time() - t)
            if wait > 0:
                time.sleep(wait)


def main():
    if device != "cpu" and args.mem_frac > 0:
        torch.cuda.set_per_process_memory_fraction(args.mem_frac, 0)
    if args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)
        cv2.setNumThreads(args.cpu_threads)

    threads = [threading.Thread(target=capture_loop, daemon=True)]
    threads += [threading.Thread(target=infer_loop, args=(i,), daemon=True)
                for i in range(args.workers)]
    for t in threads:
        t.start()

    start = t_stat = time.time()
    n_prev = b_prev = 0
    inf_fps = avg_batch = 0.0
    gpu_util, vram, gpu_txt = 0, 0.0, ""
    hist = {"inf": [], "batch": [], "gpu": []}

    log_f = log_w = None
    if args.log:
        log_f = open(args.log, "w", newline="")
        log_w = csv.writer(log_f)
        log_w.writerow(["t_s", "capture_fps", "inference_fps", "batch_ms",
                        "avg_batch", "dropped", "gpu_util_pct", "vram_mb"])

    while not stop.is_set():
        with lock:
            frame, dets = state["frame"], list(state["dets"])
        if frame is None:
            time.sleep(0.01)
            continue

        img = frame.copy()
        for x1, y1, x2, y2, label in dets:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img, label, (x1, max(y1 - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        now = time.time()
        if now - t_stat >= 1:
            with lock:
                n, b = counter["n"], counter["batches"]
            dt = now - t_stat
            inf_fps = (n - n_prev) / dt
            avg_batch = (n - n_prev) / max(1, b - b_prev)
            n_prev, b_prev, t_stat = n, b, now
            if gpu_handle:
                gpu_util = pynvml.nvmlDeviceGetUtilizationRates(gpu_handle).gpu
                vram = pynvml.nvmlDeviceGetMemoryInfo(gpu_handle).used / 1e6
                gpu_txt = f"GPU {gpu_util}% | VRAM {vram:.0f} MB"
            if log_w:
                log_w.writerow([f"{now - start:.1f}", f"{stats['cap_fps']:.1f}", f"{inf_fps:.1f}",
                                f"{stats['lat_ms']:.1f}", f"{avg_batch:.2f}", stats["dropped"],
                                gpu_util, f"{vram:.0f}"])
                log_f.flush()
            if inf_fps > 0:                                      # abaikan detik awal (load model)
                hist["inf"].append(inf_fps)
                hist["batch"].append(avg_batch)
                if gpu_handle:
                    hist["gpu"].append(gpu_util)

        lines = [f"Capture {stats['cap_fps']:.1f} FPS | Inference {inf_fps:.1f} FPS | batch {stats['lat_ms']:.0f} ms",
                 f"workers={args.workers} batch={args.batch} (avg {avg_batch:.1f}) skip={cfg['skip']} "
                 f"max_fps={cfg['max_fps']:.0f}",
                 f"imgsz={args.imgsz} half={half} dropped={stats['dropped']}",
                 gpu_txt]
        for i, s in enumerate(lines):
            cv2.putText(img, s, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        cv2.imshow("YOLO Parallel", img)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            cfg["skip"] += 1
        elif key in (ord("-"), ord("_")):
            cfg["skip"] = max(1, cfg["skip"] - 1)
        elif key == ord("]"):
            cfg["max_fps"] += 5
        elif key == ord("["):
            cfg["max_fps"] = max(0, cfg["max_fps"] - 5)

        if args.duration > 0 and time.time() - start >= args.duration:
            break

    stop.set()
    cv2.destroyAllWindows()
    if log_f:
        log_f.close()

    if hist["inf"]:                                              # ringkasan untuk laporan
        print(f"\n=== RINGKASAN ({len(hist['inf'])} detik data) ===")
        print(f"Konfigurasi            : workers={args.workers} batch={args.batch} "
              f"batch_wait={args.batch_wait}ms skip={args.skip} imgsz={args.imgsz} "
              f"max_fps={args.max_fps} half={half} device={device}")
        print(f"Inference FPS rata-rata: {np.mean(hist['inf']):.1f}")
        print(f"Ukuran batch rata-rata : {np.mean(hist['batch']):.2f}")
        if hist["gpu"]:
            print(f"GPU util rata-rata     : {np.mean(hist['gpu']):.0f}%")
        print(f"Frame dibuang          : {stats['dropped']}")


if __name__ == "__main__":
    main()