"""
fitur.py - ekstraksi fitur + prediksi SVM (dipakai streamlit_app.py)
Isi fungsinya disalin persis dari app.py supaya hasilnya sama dengan versi Flask.
"""
import functools
import io
import os
import warnings
import wave

import cv2
import joblib
import numpy as np
from scipy.stats import skew
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hasil", "model_svm_ruangan.joblib")
SIZE = 256


@functools.lru_cache(maxsize=1)
def load_model():
    """Model dimuat sekali per proses (aman dipanggil dari thread mana pun)."""
    return joblib.load(MODEL_PATH)


def extract_features(bgr):
    bgr = cv2.resize(bgr, (SIZE, SIZE))
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)

    feats = {}
    for i, c in enumerate(["B", "G", "R"]):
        ch = bgr[:, :, i].astype(float)
        feats[f"mean_{c}"] = float(ch.mean())
        feats[f"std_{c}"] = float(ch.std())
        feats[f"skew_{c}"] = float(skew(ch.ravel()))

    for i, c in enumerate(["H", "S", "V"]):
        ch = hsv[:, :, i].astype(float)
        feats[f"mean_hsv_{c}"] = float(ch.mean())
        feats[f"std_hsv_{c}"] = float(ch.std())
        feats[f"skew_hsv_{c}"] = float(skew(ch.ravel()))

    for i, c in enumerate(["L", "A", "B_lab"]):
        ch = lab[:, :, i].astype(float)
        feats[f"mean_lab_{c}"] = float(ch.mean())
        feats[f"std_lab_{c}"] = float(ch.std())

    g_64 = (gray // 4).astype(np.uint8)
    P = graycomatrix(
        g_64, [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=64, symmetric=True, normed=True,
    )
    feats["glcm_energy"] = float(graycoprops(P, "energy").mean())
    feats["glcm_contrast"] = float(graycoprops(P, "contrast").mean())
    feats["glcm_corr"] = float(graycoprops(P, "correlation").mean())
    feats["glcm_homog"] = float(graycoprops(P, "homogeneity").mean())
    p = P.mean(axis=(2, 3))
    p = p[p > 0]
    feats["glcm_entropy"] = float(-(p * np.log2(p)).sum())

    edges_low = cv2.Canny(gray, 30, 100)
    edges_mid = cv2.Canny(gray, 50, 150)
    feats["edge_density_low"] = float(np.count_nonzero(edges_low) / (SIZE * SIZE))
    feats["edge_density_mid"] = float(np.count_nonzero(edges_mid) / (SIZE * SIZE))

    contours, _ = cv2.findContours(edges_mid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    feats["num_contours"] = int(len(contours))
    areas = [cv2.contourArea(cnt) for cnt in contours]
    feats["contour_area_mean"] = float(np.mean(areas)) if len(areas) > 0 else 0.0
    feats["contour_area_std"] = float(np.std(areas)) if len(areas) > 0 else 0.0

    h_third = SIZE // 3
    top_e = edges_mid[:h_third, :]
    mid_e = edges_mid[h_third:2 * h_third, :]
    bot_e = edges_mid[2 * h_third:, :]
    feats["edge_density_top"] = float(np.count_nonzero(top_e) / (SIZE * h_third))
    feats["edge_density_mid"] = float(np.count_nonzero(mid_e) / (SIZE * h_third))
    feats["edge_density_bot"] = float(np.count_nonzero(bot_e) / (SIZE * h_third))
    feats["clutter_ratio_bot_top"] = float((feats["edge_density_bot"] + 1e-4) / (feats["edge_density_top"] + 1e-4))
    feats["clutter_ratio_mid_top"] = float((feats["edge_density_mid"] + 1e-4) / (feats["edge_density_top"] + 1e-4))

    orb = cv2.ORB_create(nfeatures=1000)
    kp = orb.detect(gray, None)
    feats["num_keypoints_total"] = int(len(kp))
    bot_kp = [k for k in kp if k.pt[1] >= SIZE // 2]
    top_kp = [k for k in kp if k.pt[1] < SIZE // 2]
    feats["num_keypoints_bottom"] = int(len(bot_kp))
    feats["kp_ratio_bottom"] = float(len(bot_kp) / (len(kp) + 1e-5))

    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    feats["lbp_mean"] = float(lbp.mean())
    feats["lbp_std"] = float(lbp.std())
    return feats


def predict_from_features(model, feats):
    if model is None:
        raise FileNotFoundError(f"Model belum dimuat dari: {MODEL_PATH}")

    feature_names = getattr(model, "feature_names_in_", None)
    if feature_names is not None:
        x = np.array([[feats[name] for name in feature_names]], dtype=np.float64)
    else:
        x = np.array([list(feats.values())], dtype=np.float64)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="X does not have valid feature names")
        pred_label = str(model.predict(x)[0])
        probas = model.predict_proba(x)[0]

    proba_dict = {str(cls): float(proba) for cls, proba in zip(model.classes_, probas)}
    return pred_label, proba_dict


# ------------------------------------------------------------------
# Suara peringatan
# ------------------------------------------------------------------
def _beep_wav(freqs, dur=0.18, sr=22050):
    """Fallback kalau gTTS tidak tersedia: rangkaian bip sederhana (WAV)."""
    chunks = []
    for f in freqs:
        t = np.linspace(0, dur, int(sr * dur), endpoint=False)
        env = np.minimum(1, np.minimum(t, dur - t) * 60)
        chunks.append(0.4 * np.sin(2 * np.pi * f * t) * env)
        chunks.append(np.zeros(int(sr * 0.04)))
    pcm = (np.concatenate(chunks) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


@functools.lru_cache(maxsize=4)
def get_audio(state):
    """Return (bytes, mime). Suara ucapan Indonesia via gTTS, fallback bip."""
    text = "Berantakan, tolong dirapikan" if state == "berantakan" else "Rapi"
    try:
        from gtts import gTTS
        buf = io.BytesIO()
        gTTS(text=text, lang="id").write_to_fp(buf)
        data = buf.getvalue()
        if data:
            return data, "audio/mp3"
    except Exception:
        pass
    freqs = (880, 660, 880) if state == "berantakan" else (660, 990)
    return _beep_wav(freqs), "audio/wav"