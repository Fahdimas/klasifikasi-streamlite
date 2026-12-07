"""
Deteksi Real-Time: Rapi atau Berantakan (Streamlit + streamlit-webrtc + SVM RBF)

Jalankan:  streamlit run streamlit_app.py
Kamera di HP hanya jalan lewat HTTPS (atau localhost).
"""
import time

import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer

import fitur
from live_processor import Processor

STABLE_TICKS = 3        # status harus stabil N kali baca sebelum bunyi (anti salah alarm)
REPEAT_MESSY_S = 8      # selama masih berantakan, ulangi peringatan tiap N detik
POLL_S = 0.25

RTC_CONFIG = {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}

st.set_page_config(page_title="Deteksi Rapi / Berantakan", page_icon="👟", layout="centered")

st.markdown(
    """
    <style>
      audio, div[data-testid="stAudio"] { display: none !important; }
      .verdict { text-align:center; border-radius:16px; padding:22px 10px; margin-top:8px; }
      .verdict .k { font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; font-weight:800; opacity:.7; }
      .verdict .l { font-size:clamp(2.2rem,10vw,3.8rem); font-weight:900; line-height:1.1; margin-top:4px; }
    </style>
    """,
    unsafe_allow_html=True,
)

THEME = {
    "rapi": ("#E1F5F0", "#0E8A72", "RAPI"),
    "berantakan": ("#FDEAEF", "#C8234C", "BERANTAKAN"),
    None: ("#EEF2F3", "#64748B", "—"),
}


def render_verdict(placeholder, state):
    bg, fg, text = THEME[state]
    placeholder.markdown(
        f'<div class="verdict" style="background:{bg};color:{fg}">'
        f'<div class="k">Status Sepatu</div><div class="l">{text}</div></div>',
        unsafe_allow_html=True,
    )


st.title("👟 Deteksi Real-Time")
st.caption("Arahkan kamera ke sepatu di lab. Klik **START**, lalu izinkan akses kamera.")

try:
    fitur.load_model()
except Exception as exc:
    st.error(f"Model tidak bisa dimuat dari `{fitur.MODEL_PATH}`: {exc}")
    st.stop()

sound_on = st.toggle("🔊 Suara", value=True)

ctx = webrtc_streamer(
    key="rapi-live",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={
        "video": {"facingMode": "environment", "width": {"ideal": 640}, "height": {"ideal": 480}},
        "audio": False,
    },
    video_processor_factory=Processor,
    async_processing=True,
)

verdict_ph = st.empty()
info_ph = st.empty()
sound_ph = st.empty()
render_verdict(verdict_ph, None)


def play(state):
    data, mime = fitur.get_audio(state)
    sound_ph.empty()          # kosongkan dulu supaya elemen audio dibuat ulang dan autoplay jalan lagi
    time.sleep(0.15)
    sound_ph.audio(data, format=mime, autoplay=True)


if ctx.state.playing:
    if sound_on:              # siapkan suara di awal supaya tidak telat saat dibutuhkan
        fitur.get_audio("berantakan")
        fitur.get_audio("rapi")

    announced, cand, cand_n, last_sound = None, None, 0, 0.0

    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            state, latency_ms, error = proc.snapshot()
            render_verdict(verdict_ph, state)
            if error:
                info_ph.warning(error)
            elif state:
                info_ph.caption(f"Latensi model: {latency_ms:.0f} ms")

            if state and sound_on:
                cand_n = cand_n + 1 if state == cand else 1
                cand = state
                if cand_n >= STABLE_TICKS:
                    now = time.time()
                    if state != announced:
                        announced = state
                        last_sound = now
                        play(state)
                    elif state == "berantakan" and now - last_sound > REPEAT_MESSY_S:
                        last_sound = now
                        play(state)
        time.sleep(POLL_S)
