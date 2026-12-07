"""
live_processor.py - pemroses video real-time untuk streamlit-webrtc.

recv() hanya menggambar bingkai + label di video (cepat, lancar).
Klasifikasi SVM jalan di thread terpisah pada frame terbaru, jadi video
tidak tersendat walau model butuh ~50-200 ms per frame.
"""
import threading
import time
from collections import deque

import av
import cv2

import fitur

SIZE = fitur.SIZE
SMOOTH_N = 5            # rata-rata N prediksi terakhir biar label tidak kedip-kedip
IDLE_EXIT_S = 15        # thread berhenti kalau tidak ada frame masuk selama ini

# Warna BGR (OpenCV)
COLOR = {
    "rapi": (114, 138, 14),        # hijau  #0E8A72
    "berantakan": (76, 35, 200),   # merah  #C8234C
    None: (139, 116, 100),         # abu    (belum ada hasil)
}
TEXT = {"rapi": "RAPI", "berantakan": "BERANTAKAN", None: "MENUNGGU..."}


class Processor:
    """Kompatibel dengan video_processor_factory (butuh recv())."""

    def __init__(self):
        self._lock = threading.Lock()
        self._latest = None
        self._recent = deque(maxlen=SMOOTH_N)
        self._state = None
        self._latency_ms = 0.0
        self._error = None
        self._last_frame_t = time.time()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- dipanggil streamlit-webrtc untuk tiap frame kamera ----
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        small = cv2.resize(img, (SIZE, SIZE))   # sama dengan resize di backend Flask
        with self._lock:
            self._latest = small
            self._last_frame_t = time.time()
            state = self._state
        self._draw_overlay(img, state)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    def _draw_overlay(self, img, state):
        h, w = img.shape[:2]
        color = COLOR[state]
        thick = max(6, w // 55)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, thick)

        text = TEXT[state]
        scale = max(0.7, w / 640 * 0.95)
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        pad = 10
        x0, y0 = thick + 8, thick + 8
        cv2.rectangle(img, (x0, y0), (x0 + tw + 2 * pad, y0 + th + base + 2 * pad), color, -1)
        cv2.putText(img, text, (x0 + pad, y0 + pad + th), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, (255, 255, 255), 2, cv2.LINE_AA)

    # ---- thread klasifikasi ----
    def _worker(self):
        try:
            model = fitur.load_model()
        except Exception as exc:
            with self._lock:
                self._error = f"Gagal memuat model: {exc}"
            return

        while True:
            with self._lock:
                frame, self._latest = self._latest, None
                idle = time.time() - self._last_frame_t
            if idle > IDLE_EXIT_S:
                return
            if frame is None:
                time.sleep(0.03)
                continue
            try:
                t0 = time.perf_counter()
                feats = fitur.extract_features(frame)
                _, proba = fitur.predict_from_features(model, feats)
                ms = (time.perf_counter() - t0) * 1000.0
                p_messy = float(proba.get("berantakan", 0.0))
                with self._lock:
                    self._recent.append(p_messy)
                    avg = sum(self._recent) / len(self._recent)
                    self._state = "berantakan" if avg >= 0.5 else "rapi"
                    self._latency_ms = ms
                    self._error = None
            except Exception as exc:
                with self._lock:
                    self._error = f"Gagal memproses frame: {exc}"
                time.sleep(0.5)

    # ---- dibaca oleh halaman Streamlit ----
    def snapshot(self):
        with self._lock:
            return self._state, self._latency_ms, self._error
