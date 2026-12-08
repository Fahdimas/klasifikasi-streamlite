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
POLL_S = 0.4            # jeda baca hasil (lebih jarang = lebih ringan di HP & server)


def build_rtc_config():
    """STUN dulu. Kalau TURN diisi di Secrets Streamlit, dipakai juga (jauh lebih stabil di data seluler/NAT)."""
    servers = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302"]}]
    try:
        url = st.secrets.get("TURN_URL", "")
        if url:
            servers.append({
                "urls": [u.strip() for u in str(url).split(",") if u.strip()],
                "username": str(st.secrets.get("TURN_USERNAME", "")),
                "credential": str(st.secrets.get("TURN_CREDENTIAL", "")),
            })
    except Exception:
        pass            # tidak ada secrets -> cukup STUN
    return {"iceServers": servers}


RTC_CONFIG = build_rtc_config()

st.set_page_config(page_title="Deteksi Rapi / Berantakan", page_icon="👟", layout="centered")

st.markdown(
    """
    <style>
      audio, div[data-testid="stAudio"] { display: none !important; }
      .verdict { text-align:center; border-radius:16px; padding:22px 10px; margin-top:8px; }
      .verdict .k { font-size:.78rem; letter-spacing:.08em; text-transform:uppercase; font-weight:800; opacity:.7; }
      .verdict .l { font-size:clamp(2.2rem,10vw,3.8rem); font-weight:900; line-height:1.1; margin-top:4px; }
      .verdict .s { font-size:.85rem; font-weight:600; margin-top:6px; opacity:.85; }
    </style>
    """,
    unsafe_allow_html=True,
)

THEME = {
    "rapi": ("#E1F5F0", "#0E8A72", "RAPI"),
    "berantakan": ("#FDEAEF", "#C8234C", "BERANTAKAN"),
    None: ("#EEF2F3", "#64748B", "—"),
    "gerak": ("#FEF3C7", "#B45309", "ADA GERAKAN"),
}


def render_verdict(placeholder, state, held=None):
    bg, fg, text = THEME[state]
    sub = ""
    if state == "gerak":
        last = {"rapi": "RAPI", "berantakan": "BERANTAKAN"}.get(held, "belum ada")
        sub = f'<div class="s">Hasil terakhir ditahan: {last}. Menunggu gambar diam...</div>'
    placeholder.markdown(
        f'<div class="verdict" style="background:{bg};color:{fg}">'
        f'<div class="k">Status Sepatu</div><div class="l">{text}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def render_events(placeholder, events):
    if not events:
        placeholder.caption("Riwayat perubahan: belum ada.")
        return
    name = {None: "awal", "rapi": "RAPI", "berantakan": "BERANTAKAN"}
    lines = [
        f"- `{t.strftime('%H:%M:%S')}` {name[a]} → **{name[b]}**" if a else
        f"- `{t.strftime('%H:%M:%S')}` terdeteksi pertama: **{name[b]}**"
        for t, a, b in reversed(events)
    ]
    placeholder.markdown("**Riwayat perubahan** (WIB)\n\n" + "\n".join(lines))


st.title("👟 Deteksi Real-Time")
st.caption("Arahkan kamera ke sepatu di lab. Klik **START**, lalu izinkan akses kamera.")

try:
    fitur.load_model()
except Exception as exc:
    st.error(f"Model tidak bisa dimuat dari `{fitur.MODEL_PATH}`: {exc}")
    st.stop()

col_a, col_b = st.columns([1, 1])
with col_a:
    sound_on = st.toggle("🔊 Suara", value=True)
    hold_motion = st.toggle("✋ Tahan saat ada gerakan", value=True,
                            help="Matikan kalau kamera dipegang tangan / goyang, supaya tetap memindai.")
with col_b:
    test_clicked = st.button("Tes suara")

ctx = webrtc_streamer(
    key="rapi-live",
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=RTC_CONFIG,
    media_stream_constraints={
        "video": {"facingMode": "environment", "width": {"ideal": 480}, "height": {"ideal": 360},
                  "frameRate": {"ideal": 15}},
        "audio": False,
    },
    video_processor_factory=Processor,
    async_processing=True,
)

if not ctx.state.playing and getattr(ctx.state, "signalling", False):
    st.info("⏳ Menyambungkan kamera... di HP bisa 10-30 detik. Jangan ditutup dulu.")

verdict_ph = st.empty()
info_ph = st.empty()
sound_ph = st.empty()
test_ph = st.empty()
events_ph = st.empty()
render_verdict(verdict_ph, None)
render_events(events_ph, [])
st.caption("🔒 Tidak ada gambar atau data yang disimpan di server. Semua diproses di memori dan hilang saat ditutup.")


_play_count = [0]


def play(state, placeholder=None):
    """Bunyikan suara. Tidak boleh sampai mematikan loop deteksi kalau gagal."""
    ph = placeholder or sound_ph
    try:
        data, mime = fitur.get_audio(state)
        # Streamlit memberi ID elemen dari isi audio: data yang sama dua kali dalam satu run
        # menyebabkan StreamlitDuplicateElementId. Tambah byte kosong di ujung (tidak terdengar)
        # supaya tiap panggilan unik.
        _play_count[0] += 1
        data = data + b"\x00" * _play_count[0]
        ph.empty()            # kosongkan dulu supaya elemen audio dibuat ulang dan autoplay jalan lagi
        time.sleep(0.15)
        ph.audio(data, format=mime, autoplay=True)
    except Exception as exc:
        info_ph.warning(f"Suara gagal diputar: {exc}")


if test_clicked:
    play("berantakan", test_ph)   # tombol = interaksi user, jadi browser mengizinkan suara

if ctx.state.playing:
    if sound_on:              # siapkan suara di awal supaya tidak telat saat dibutuhkan
        fitur.get_audio("berantakan")
        fitur.get_audio("rapi")

    announced, cand, cand_n, last_sound = None, None, 0, 0.0
    last_shown, last_n_events, last_error, last_info_t = None, -1, None, 0.0

    while ctx.state.playing:
        proc = ctx.video_processor
        if proc is not None:
            proc.hold_on_motion = hold_motion
            state, latency_ms, error, moving, events = proc.snapshot()

            # Update layar hanya kalau ada yang berubah (kurangi lalu lintas ke HP)
            shown = ("gerak" if moving else state, state)
            if shown != last_shown:
                render_verdict(verdict_ph, shown[0], held=shown[1])
                last_shown = shown
            if len(events) != last_n_events:
                render_events(events_ph, events)
                last_n_events = len(events)
            if error != last_error:
                if error:
                    info_ph.warning(error)
                last_error = error
            elif not error and state and time.time() - last_info_t > 2:
                info_ph.caption(f"Latensi model: {latency_ms:.0f} ms")
                last_info_t = time.time()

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