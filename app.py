"""Aplikasi web prediksi churn pelanggan WiFi (Gradio).
Model: pipeline scikit-learn hasil training di Google Colab (model_churn.joblib).
"""
import os
import joblib
import pandas as pd
import gradio as gr

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "."
model = joblib.load(os.path.join(BASE_DIR, "model_churn.joblib"))

# Kolom yang diminta model diambil langsung dari model yang tersimpan
FEATURES = list(model.feature_names_in_)

YN = ["Yes", "No"]
YNI = ["Yes", "No", "No internet service"]


def kategori_risiko(p):
    if p < 0.40:
        return "Rendah", "Pelanggan relatif aman. Pertahankan kualitas layanan."
    if p < 0.70:
        return "Sedang", "Pantau pelanggan ini dan tawarkan paket atau layanan tambahan."
    return "Tinggi", "Prioritaskan program retensi: hubungi pelanggan, tawarkan promo atau upgrade kontrak."


def prediksi(gender, senior, partner, dependents, tenure, monthly, total, contract,
             internet, phone, multiple, security, backup, protection, tech,
             tv, movies, paperless, payment):
    if tenure is None or monthly is None or tenure < 0 or monthly <= 0:
        raise gr.Error("Lama berlangganan harus 0 atau lebih, dan tagihan bulanan harus lebih dari 0.")
    if total is None or total <= 0:
        total = float(tenure) * float(monthly)          # hitung otomatis jika kosong

    data = {
        "gender": gender, "SeniorCitizen": 1 if senior == "Ya" else 0, "Partner": partner,
        "Dependents": dependents, "tenure": int(tenure), "PhoneService": phone,
        "MultipleLines": multiple, "InternetService": internet, "OnlineSecurity": security,
        "OnlineBackup": backup, "DeviceProtection": protection, "TechSupport": tech,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": float(monthly), "TotalCharges": float(total),
        "customerID": "WEB-APP",                          # hanya dipakai jika model memintanya
    }
    df = pd.DataFrame([[data[f] for f in FEATURES]], columns=FEATURES)
    p = float(model.predict_proba(df)[0, 1])
    level, saran = kategori_risiko(p)
    return {"Churn": p, "Tidak churn": 1 - p}, f"Risiko {level} ({p * 100:.1f}%)", saran


with gr.Blocks(title="Prediksi Churn Pelanggan WiFi") as demo:
    gr.Markdown("# Prediksi Churn Pelanggan WiFi\n"
                "Isi data pelanggan, lalu klik **Prediksi** untuk melihat risiko berhenti berlangganan.")
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Profil pelanggan")
            gender = gr.Dropdown(["Male", "Female"], value="Male", label="Jenis kelamin")
            senior = gr.Dropdown(["Tidak", "Ya"], value="Tidak", label="Lansia (65+)")
            partner = gr.Dropdown(YN, value="No", label="Punya pasangan")
            dependents = gr.Dropdown(YN, value="No", label="Punya tanggungan")
            gr.Markdown("### Langganan dan tagihan")
            tenure = gr.Number(value=12, label="Lama berlangganan (bulan)", precision=0)
            monthly = gr.Number(value=70, label="Tagihan bulanan")
            total = gr.Number(value=None, label="Total tagihan (kosongkan = otomatis)")
            contract = gr.Dropdown(["Month-to-month", "One year", "Two year"],
                                   value="Month-to-month", label="Jenis kontrak")
            paperless = gr.Dropdown(YN, value="Yes", label="Tagihan tanpa kertas")
            payment = gr.Dropdown(["Electronic check", "Mailed check",
                                   "Bank transfer (automatic)", "Credit card (automatic)"],
                                  value="Electronic check", label="Metode pembayaran")
        with gr.Column():
            gr.Markdown("### Layanan")
            internet = gr.Dropdown(["DSL", "Fiber optic", "No"], value="Fiber optic",
                                   label="Layanan internet/WiFi")
            phone = gr.Dropdown(YN, value="Yes", label="Layanan telepon")
            multiple = gr.Dropdown(["No", "Yes", "No phone service"], value="No",
                                   label="Banyak jalur telepon")
            security = gr.Dropdown(YNI, value="No", label="Keamanan online")
            backup = gr.Dropdown(YNI, value="No", label="Cadangan data online")
            protection = gr.Dropdown(YNI, value="No", label="Proteksi perangkat")
            tech = gr.Dropdown(YNI, value="No", label="Dukungan teknis")
            tv = gr.Dropdown(YNI, value="No", label="Streaming TV")
            movies = gr.Dropdown(YNI, value="No", label="Streaming film")
    btn = gr.Button("Prediksi", variant="primary")
    gr.Markdown("### Hasil prediksi")
    hasil = gr.Label(label="Probabilitas")
    risiko = gr.Textbox(label="Tingkat risiko")
    saran = gr.Textbox(label="Saran")

    btn.click(prediksi,
              inputs=[gender, senior, partner, dependents, tenure, monthly, total, contract,
                      internet, phone, multiple, security, backup, protection, tech,
                      tv, movies, paperless, payment],
              outputs=[hasil, risiko, saran])
    gr.Markdown("Muhammad Burhanudin Akmal (202343501637) | Tugas Besar Machine Learning")

if __name__ == "__main__":
    demo.launch()
