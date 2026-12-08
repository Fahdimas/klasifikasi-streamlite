"""
live_processor.py - pemroses video real-time untuk streamlit-webrtc.

recv() hanya menggambar bingkai + label di video (cepat, lancar).
Klasifikasi SVM jalan di thread terpisah pada frame terbaru, jadi video
tidak tersendat walau model butuh ~50-200 ms per frame.
"""
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone

import av
import cv2
import numpy as np

import fitur

SIZE = fitur.SIZE
SMOOTH_N = 5            # rata-rata N prediksi terakhir biar label tidak kedip-kedip
IDLE_EXIT_S = 15        # thread berhenti kalau frame berhenti masuk selama ini
STARTUP_WAIT_S = 180    # sebelum frame pertama: sambungan WebRTC di HP bisa lama, jangan menyerah dulu
MIN_SAMPLES = 3         # butuh minimal N prediksi sebelum status boleh berubah

# Deteksi gerakan (orang lewat). Bisa disetel kalau kamera/lab-nya beda.
MOTION_PIXEL_DIFF = 25  # selisih kecerahan piksel (0-255) yang dianggap "berubah"
MOTION_FRACTION = 0.03  # kalau >3% piksel berubah -> dianggap ada gerakan
STILL_S = 1.5           # gambar harus diam selama N detik sebelum dipindai ulang
MOTION_CHECK_S = 0.15   # bandingkan dengan gambar N detik sebelumnya

WIB = timezone(timedelta(hours=7))
MAX_EVENTS = 20

# Warna BGR (OpenCV)
COLOR = {
    "rapi": (114, 138, 14),        # hijau  #0E8A72
    "berantakan": (76, 35, 200),   # merah  #C8234C
    None: (139, 116, 100),         # abu    (belum ada hasil)
    "gerak": (11, 158, 245),       # oranye (ada gerakan, hasil ditahan)
}
TEXT = {"rapi": "RAPI", "berantakan": "BERANTAKAN", None: "MENUNGGU...", "gerak": "ADA GERAKAN"}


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
        self._got_frame = False
        # gerakan
        self.hold_on_motion = True          # diatur dari halaman Streamlit
        self._prev_gray = None
        self._prev_gray_t = 0.0
        self._last_motion_t = 0.0
        self._need_reset = False
        # catatan perubahan status (hanya di memori)
        self._events = deque(maxlen=MAX_EVENTS)
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- dipanggil streamlit-webrtc untuk tiap frame kamera ----
    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        small = cv2.resize(img, (SIZE, SIZE))   # sama dengan resize di backend Flask
        now = time.time()
        self._update_motion(small, now)
        with self._lock:
            self._latest = small
            self._last_frame_t = now
            self._got_frame = True
            state = self._state
            moving = self._is_moving(now)
        self._draw_overlay(img, "gerak" if moving else state)
        return av.VideoFrame.from_ndarray(img, format="bgr24")

    # ---- deteksi gerakan ----
    def _update_motion(self, small_bgr, now):
        if now - self._prev_gray_t < MOTION_CHECK_S:
            return
        gray = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(small_bgr, (64, 64)), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self._prev_gray is not None:
            diff = cv2.absdiff(gray, self._prev_gray)
            frac = np.count_nonzero(diff > MOTION_PIXEL_DIFF) / diff.size
            if frac > MOTION_FRACTION:
                self._last_motion_t = now
        self._prev_gray = gray
        self._prev_gray_t = now

    def _is_moving(self, now):
        return self.hold_on_motion and (now - self._last_motion_t) < STILL_S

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
                limit = IDLE_EXIT_S if self._got_frame else STARTUP_WAIT_S
            if idle > limit:
                return
            if frame is None:
                time.sleep(0.03)
                continue
            with self._lock:
                moving = self._is_moving(time.time())
                if moving:
                    self._need_reset = True      # setelah diam, buang prediksi lama
            if moving:
                continue                         # hasil terakhir ditahan, jangan klasifikasi
            try:
                t0 = time.perf_counter()
                feats = fitur.extract_features(frame)
                _, proba = fitur.predict_from_features(model, feats)
                ms = (time.perf_counter() - t0) * 1000.0
                p_messy = float(proba.get("berantakan", 0.0))
                with self._lock:
                    if self._need_reset:
                        self._recent.clear()
                        self._need_reset = False
                    self._recent.append(p_messy)
                    self._latency_ms = ms
                    self._error = None
                    if len(self._recent) >= MIN_SAMPLES:
                        avg = sum(self._recent) / len(self._recent)
                        new_state = "berantakan" if avg >= 0.5 else "rapi"
                        if new_state != self._state:
                            self._events.append((datetime.now(WIB), self._state, new_state))
                            self._state = new_state
            except Exception as exc:
                with self._lock:
                    self._error = f"Gagal memproses frame: {exc}"
                time.sleep(0.5)

    # ---- dibaca oleh halaman Streamlit ----
    def snapshot(self):
        """(status terakhir, latensi ms, error, sedang ada gerakan?, daftar perubahan)"""
        with self._lock:
            return (self._state, self._latency_ms, self._error,
                    self._is_moving(time.time()), list(self._events))