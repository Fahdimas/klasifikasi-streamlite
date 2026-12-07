# Deteksi Real-Time: Rapi atau Berantakan (Streamlit)

Kamera real-time + model SVM RBF (sama dengan versi Flask). Hasil tampil sebagai
label RAPI / BERANTAKAN di video dan kartu status, dengan suara peringatan.

## Struktur
```
klasifikasi-streamlit/
├── streamlit_app.py     # halaman Streamlit (UI, suara)
├── live_processor.py    # pemroses video real-time (thread klasifikasi)
├── fitur.py             # ekstraksi fitur + prediksi (identik dengan app.py Flask)
├── hasil/
│   └── model_svm_ruangan.joblib   # <-- COPY MODEL KAMU KE SINI
├── requirements.txt
├── Dockerfile
└── docker-compose.yml
```

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```
Buka `http://localhost:8501`. Kamera di HP hanya jalan lewat HTTPS.

## Jalankan dengan Docker
```bash
docker compose up --build -d
```
Port host default 8501 (ubah di `docker-compose.yml`).
Kalau di belakang proxy/domain, pastikan WebSocket di-forward (Streamlit butuh itu).
