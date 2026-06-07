import streamlit as st
import pickle
import numpy as np
import pandas as pd
import base64

st.set_page_config(
    page_title="Stress Detection System",
    page_icon="🧠",
    layout="centered",
    initial_sidebar_state="collapsed",
)

if "page" not in st.session_state:
    st.session_state.page = "home"

# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    with open("rf_stress_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open("encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    with open("features.pkl", "rb") as f:
        features = pickle.load(f)
    return model, encoders, features

model, encoders, features = load_artifacts()

@st.cache_data
def load_rules():
    return pd.read_csv("baru.csv")

rules_df = load_rules()

# ── CSS ────────────────────────────────────────────────────────────────────────

def get_base64_bg(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

bg_base64 = get_base64_bg("background.jpg")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');
html, body, [class*="css"] {{ font-family: 'Inter', sans-serif; }}
#MainMenu, footer, header {{ visibility: hidden; }}

.stApp {{
    background-image: url("data:image/jpg;base64,{bg_base64}");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
    min-height: 100vh;
}}

/* ── PAGE OVERLAY ── */
.stApp::before {{
    content: '';
    position: fixed;
    inset: 0;
    background: rgba(230, 238, 255, 0.35);
    pointer-events: none;
    z-index: 0;
}}

/* ── HERO ── */
.hero-wrap {{
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 3.5rem 1rem 2rem;
    text-align: center;
}}
.hero-badge {{
    background: rgba(99,102,241,0.12);
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 99px;
    color: #4338ca;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    padding: 0.35rem 1rem;
    margin-bottom: 1.5rem;
    text-transform: uppercase;
}}
.hero-title {{
    font-size: 3.2rem;
    font-weight: 900;
    background: linear-gradient(90deg, #4f46e5 0%, #2563eb 50%, #0ea5e9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 1.2rem;
}}
.hero-sub {{
    color: #374151;
    font-size: 1.1rem;
    line-height: 1.7;
    max-width: 560px;
    margin-bottom: 2.5rem;
}}

/* ── FEATURE CARDS ── */
.feat-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 2rem 0;
}}
.feat-card {{
    background: rgba(255,255,255,0.55);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 16px;
    padding: 1.4rem 1rem;
    text-align: center;
    transition: transform .2s, border-color .2s, box-shadow .2s;
}}
.feat-card:hover {{ transform: translateY(-4px); border-color: rgba(99,102,241,0.45); box-shadow: 0 8px 24px rgba(79,70,229,0.12); }}
.feat-icon {{ font-size: 2rem; margin-bottom: 0.6rem; }}
.feat-title {{ color: #1e1b4b; font-size: 0.9rem; font-weight: 700; margin-bottom: 0.3rem; }}
.feat-desc  {{ color: #6b7280; font-size: 0.78rem; line-height: 1.5; }}

/* ── HOW IT WORKS ── */
.how-title {{
    text-align: center;
    color: #1e1b4b;
    font-size: 1.6rem;
    font-weight: 800;
    margin: 3rem 0 1.5rem;
}}
.step-row {{
    display: flex;
    gap: 1rem;
    margin-bottom: 1rem;
    align-items: flex-start;
    background: rgba(255,255,255,0.55);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(99,102,241,0.15);
    border-radius: 14px;
    padding: 1rem 1.2rem;
}}
.step-num {{
    background: linear-gradient(135deg, #4f46e5, #2563eb);
    color: white;
    font-weight: 800;
    font-size: 1rem;
    width: 38px;
    height: 38px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}}
.step-text {{ color: #374151; font-size: 0.9rem; line-height: 1.6; padding-top: 0.4rem; }}
.step-text b {{ color: #1e1b4b; }}

/* ── STATS ── */
.stats-row {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1rem;
    margin: 2.5rem 0;
}}
.stat-card {{
    background: rgba(255,255,255,0.55);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(99,102,241,0.18);
    border-radius: 16px;
    padding: 1.2rem;
    text-align: center;
}}
.stat-num {{ font-size: 2rem; font-weight: 900; background: linear-gradient(90deg,#4f46e5,#2563eb); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }}
.stat-lbl {{ color: #6b7280; font-size: 0.78rem; margin-top: 0.2rem; }}

/* ── CTA BUTTON ── */
.stButton > button {{
    width: 100%;
    background: linear-gradient(90deg, #4f46e5, #2563eb);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 0.95rem 1.5rem;
    font-size: 1.08rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    cursor: pointer;
    transition: all 0.3s ease;
    box-shadow: 0 4px 28px rgba(79,70,229,0.4);
    margin-top: 0.5rem;
}}
.stButton > button:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 36px rgba(79,70,229,0.6);
}}

/* ── FORM PAGE ── */
.section-label {{
    color: #4338ca;
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    margin-bottom: 1rem;
    padding-bottom: 0.4rem;
    border-bottom: 1px solid rgba(67,56,202,0.25);
}}
label, .stSelectbox label, .stSlider label, .stNumberInput label, .stTextInput label {{
    color: #1e1b4b !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
}}
.stSelectbox > div > div {{
    background: rgba(255,255,255,0.7) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
    color: #1e1b4b !important;
}}
.stNumberInput > div > div > input,
.stTextInput > div > div > input {{
    background: rgba(255,255,255,0.7) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    border-radius: 10px !important;
    color: #1e1b4b !important;
}}
.back-btn > button {{
    background: rgba(255,255,255,0.6) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    color: #4338ca !important;
    box-shadow: none !important;
}}

/* ── RESULT ── */
.result-low {{
    background: linear-gradient(135deg, rgba(209,250,229,0.8), rgba(167,243,208,0.6));
    backdrop-filter: blur(10px);
    border: 1.5px solid #10b981; border-radius: 20px; padding: 2rem; text-align: center;
}}
.result-medium {{
    background: linear-gradient(135deg, rgba(254,243,199,0.8), rgba(253,230,138,0.6));
    backdrop-filter: blur(10px);
    border: 1.5px solid #f59e0b; border-radius: 20px; padding: 2rem; text-align: center;
}}
.result-high {{
    background: linear-gradient(135deg, rgba(254,226,226,0.8), rgba(252,165,165,0.6));
    backdrop-filter: blur(10px);
    border: 1.5px solid #ef4444; border-radius: 20px; padding: 2rem; text-align: center;
}}
.result-emoji {{ font-size: 3.5rem; margin-bottom: 0.5rem; }}
.result-level {{ font-size: 1.9rem; font-weight: 800; margin-bottom: 0.4rem; }}
.result-desc  {{ color: #374151; font-size: 0.95rem; line-height: 1.6; }}

.prob-bar-bg {{
    background: rgba(99,102,241,0.12);
    border-radius: 99px; height: 10px;
    margin: 0.3rem 0 0.9rem; overflow: hidden;
}}
.prob-bar-fill {{ height: 100%; border-radius: 99px; }}
.bar-low    {{ background: linear-gradient(90deg, #10b981, #34d399); }}
.bar-medium {{ background: linear-gradient(90deg, #f59e0b, #fbbf24); }}
.bar-high   {{ background: linear-gradient(90deg, #ef4444, #f87171); }}
.prob-label {{
    display: flex; justify-content: space-between;
    color: #374151; font-size: 0.82rem; font-weight: 500;
}}
.info-box {{
    background: rgba(255,255,255,0.6);
    backdrop-filter: blur(10px);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px; padding: 1rem 1.2rem; margin-top: 1rem;
}}
.info-box p {{ color: #374151; font-size: 0.83rem; margin: 0; }}

/* divider */
hr {{ border-color: rgba(99,102,241,0.15) !important; }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HELPERS
# ══════════════════════════════════════════════════════════════════════════════
def age_to_category(age):
    if age <= 17: return "Remaja"
    elif age <= 40: return "Muda"
    else: return "Lansia"

def match_rule(age_cat, gender, sleep_dur, physical_act, screen_time,
               alcohol, smoking, work_hours, social, meditation):
    df = rules_df.copy()
    smoking_val    = "Yes" if smoking    == "Ya" else "No"
    meditation_val = "Yes" if meditation == "Ya" else "No"
    mask = (
        (df["Age_Category"] == age_cat) &
        (df["Gender"] == gender) &
        (df["Sleep_Duration"].between(sleep_dur - 0.6, sleep_dur + 0.6)) &
        (df["Physical_Activity"] == physical_act) &
        (df["Screen_Time"].between(screen_time - 1, screen_time + 1)) &
        (df["Alcohol_Intake"] == alcohol) &
        (df["Smoking_Habit"] == smoking_val) &
        (df["Work_Hours"].between(work_hours - 1, work_hours + 1)) &
        (df["Social_Interactions"] == social) &
        (df["Meditation_Practice"] == meditation_val)
    )
    matched = df[mask]
    if not matched.empty:
        row = matched.iloc[0]
        return row["Rule ID"], row["Stress_Detection"]
    return None, None


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — LANDING / INTRODUCTION
# ══════════════════════════════════════════════════════════════════════════════
def page_home():
    # Hero
    st.markdown("""
    <div class="hero-wrap">
        <div class="hero-badge">🧠 Expert System · Random Forest AI</div>
        <div class="hero-title">Deteksi Tingkat<br>Stres Anda</div>
        <div class="hero-sub">
            Sistem pakar berbasis kecerdasan buatan yang menganalisis gaya hidup
            dan kebiasaan harian Anda untuk mendeteksi tingkat stres secara akurat —
            <b style="color:#4f46e5">Low, Medium, atau High</b>.
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Stats
    st.markdown("""
    <div class="stats-row">
        <div class="stat-card">
            <div class="stat-num">30</div>
            <div class="stat-lbl">Rule Pakar Tersimpan</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">10</div>
            <div class="stat-lbl">Parameter Analisis</div>
        </div>
        <div class="stat-card">
            <div class="stat-num">3</div>
            <div class="stat-lbl">Kategori Deteksi</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    st.markdown("""
    <div class="feat-grid">
        <div class="feat-card">
            <div class="feat-icon">🌙</div>
            <div class="feat-title">Pola Tidur</div>
            <div class="feat-desc">Analisis kualitas dan durasi tidur harian Anda</div>
        </div>
        <div class="feat-card">
            <div class="feat-icon">🏃</div>
            <div class="feat-title">Aktivitas Fisik</div>
            <div class="feat-desc">Evaluasi tingkat olahraga dan gerak fisik</div>
        </div>
        <div class="feat-card">
            <div class="feat-icon">💼</div>
            <div class="feat-title">Beban Kerja</div>
            <div class="feat-desc">Mengukur jam kerja dan tekanan pekerjaan</div>
        </div>
        <div class="feat-card">
            <div class="feat-icon">📱</div>
            <div class="feat-title">Screen Time</div>
            <div class="feat-desc">Pantau penggunaan gadget dan dampaknya</div>
        </div>
        <div class="feat-card">
            <div class="feat-icon">🤝</div>
            <div class="feat-title">Interaksi Sosial</div>
            <div class="feat-desc">Nilai keterlibatan sosial dan dukungan sekitar</div>
        </div>
        <div class="feat-card">
            <div class="feat-icon">🧘</div>
            <div class="feat-title">Meditasi</div>
            <div class="feat-desc">Apakah Anda rutin melakukan relaksasi mental?</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # How it works
    st.markdown('<div class="how-title">Cara Kerja Sistem</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="step-row">
        <div class="step-num">1</div>
        <div class="step-text"><b>Isi Data Diri & Kebiasaan</b><br>
        Masukkan informasi seperti usia, gender, durasi tidur, aktivitas fisik, dan kebiasaan harian lainnya.</div>
    </div>
    <div class="step-row">
        <div class="step-num">2</div>
        <div class="step-text"><b>Proses oleh AI Random Forest</b><br>
        Model machine learning menganalisis pola dari 10 parameter yang Anda masukkan menggunakan algoritma Random Forest.</div>
    </div>
    <div class="step-row">
        <div class="step-num">3</div>
        <div class="step-text"><b>Terima Hasil & Rekomendasi</b><br>
        Sistem menampilkan kategori stres Anda (Low / Medium / High) beserta probabilitas dan saran tindakan.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_c, col_r = st.columns([1, 2, 1])
    with col_c:
        if st.button("🚀 Mulai Uji Kesehatan", key="btn_start"):
            st.session_state.page = "test"
            st.rerun()

    st.markdown("""
    <p style="text-align:center;color:rgba(30,27,75,0.4);font-size:0.78rem;margin-top:2rem;">
        Sistem Pakar Deteksi Stres · Random Forest · 2024
    </p>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — HEALTH TEST FORM
# ══════════════════════════════════════════════════════════════════════════════
def page_test():
    # Back button
    col_back, col_title = st.columns([1, 5])
    with col_back:
        st.markdown('<div class="back-btn">', unsafe_allow_html=True)
        if st.button("← Kembali", key="btn_back"):
            st.session_state.page = "home"
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div style="text-align:center;margin-bottom:0.2rem;">'
                '<span style="font-size:2.2rem;font-weight:900;background:linear-gradient(90deg,#4f46e5,#2563eb,#0ea5e9);'
                '-webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">'
                '🧠 Uji Kesehatan Mental</span></div>', unsafe_allow_html=True)
    st.markdown('<p style="text-align:center;color:#6b7280;margin-bottom:2rem;">'
                'Isi semua kolom di bawah ini dengan jujur untuk hasil yang akurat.</p>',
                unsafe_allow_html=True)

    with st.form("stress_form"):
        st.markdown('<div class="section-label">👤 Data Diri</div>', unsafe_allow_html=True)
        name = st.text_input("Nama Lengkap", placeholder="Masukkan nama Anda...")
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Usia (tahun)", min_value=10, max_value=80, value=25, step=1)
        with col2:
            gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])

        st.markdown('<div class="section-label">😴 Kebiasaan Tidur</div>', unsafe_allow_html=True)
        sleep_dur = st.slider("Durasi Tidur (jam/hari)", min_value=3.0, max_value=12.0, value=7.0, step=0.5)

        st.markdown('<div class="section-label">🏃 Aktivitas & Layar</div>', unsafe_allow_html=True)
        col3, col4 = st.columns(2)
        with col3:
            physical_act = st.selectbox("Aktivitas Fisik", [0, 1, 2, 3],
                format_func=lambda x: {0:"Tidak Ada",1:"Ringan",2:"Sedang",3:"Berat"}[x])
        with col4:
            screen_time = st.slider("Screen Time (jam/hari)", min_value=0.0, max_value=16.0, value=4.0, step=0.5)

        st.markdown('<div class="section-label">🍷 Gaya Hidup</div>', unsafe_allow_html=True)
        col5, col6 = st.columns(2)
        with col5:
            alcohol = st.selectbox("Konsumsi Alkohol", [0, 1, 2],
                format_func=lambda x: {0:"Tidak",1:"Kadang-kadang",2:"Sering"}[x])
        with col6:
            smoking = st.selectbox("Merokok", ["Tidak", "Ya"])

        st.markdown('<div class="section-label">💼 Pekerjaan & Sosial</div>', unsafe_allow_html=True)
        col7, col8 = st.columns(2)
        with col7:
            work_hours = st.slider("Jam Kerja (jam/hari)", min_value=0, max_value=16, value=8)
        with col8:
            social = st.selectbox("Interaksi Sosial", [1, 2, 3, 4, 5],
                format_func=lambda x: {1:"Sangat Rendah",2:"Rendah",3:"Sedang",4:"Tinggi",5:"Sangat Tinggi"}[x])

        st.markdown('<div class="section-label">🧘 Meditasi</div>', unsafe_allow_html=True)
        meditation = st.selectbox("Praktik Meditasi", ["Tidak", "Ya"])

        submitted = st.form_submit_button("🔍 Deteksi Tingkat Stres")

    if submitted:
        age_cat        = age_to_category(age)
        smoking_enc    = "Yes" if smoking    == "Ya" else "No"
        meditation_enc = "Yes" if meditation == "Ya" else "No"
        display_name   = name.strip() if name.strip() else "Anda"

        input_dict = {
            "Age_Category": age_cat, "Gender": gender,
            "Sleep_Duration": sleep_dur, "Physical_Activity": physical_act,
            "Screen_Time": screen_time, "Alcohol_Intake": alcohol,
            "Smoking_Habit": smoking_enc, "Work_Hours": work_hours,
            "Social_Interactions": social, "Meditation_Practice": meditation_enc,
        }
        input_encoded = {}
        for col, val in input_dict.items():
            if col in encoders:
                try:
                    input_encoded[col] = encoders[col].transform([val])[0]
                except Exception:
                    input_encoded[col] = val
            else:
                input_encoded[col] = val

        X    = np.array([[input_encoded[f] for f in features]])
        pred = model.predict(X)[0]
        proba = model.predict_proba(X)[0]
        prob_map = {label: float(p) for label, p in zip(model.classes_, proba)}
        p_low, p_med, p_high = prob_map.get("Low",0), prob_map.get("Medium",0), prob_map.get("High",0)

        rule_id, rule_label = match_rule(
            age_cat, gender, sleep_dur, physical_act, screen_time,
            alcohol, smoking, work_hours, social, meditation)

        st.markdown("---")
        st.markdown(f"### 📊 Hasil Deteksi untuk **{display_name}**")

        if pred == "Low":
            css_cls, emoji, color_word, desc = (
                "result-low","😌","#10b981",
                "Tingkat stres Anda <b>rendah</b>. Kondisi Anda cukup baik! Pertahankan kebiasaan positif seperti tidur cukup, olahraga teratur, dan interaksi sosial yang sehat.")
        elif pred == "Medium":
            css_cls, emoji, color_word, desc = (
                "result-medium","😐","#f59e0b",
                "Tingkat stres Anda <b>sedang</b>. Pertimbangkan untuk meningkatkan kualitas tidur, mengurangi screen time, dan mempraktikkan meditasi secara rutin.")
        else:
            css_cls, emoji, color_word, desc = (
                "result-high","😰","#ef4444",
                "Tingkat stres Anda <b>tinggi</b>. Segera ambil tindakan! Kurangi jam kerja, hindari alkohol & rokok, perbaiki durasi tidur, dan konsultasikan ke profesional.")

        st.markdown(f"""
        <div class="{css_cls}">
            <div class="result-emoji">{emoji}</div>
            <div class="result-level" style="color:{color_word};">{pred.upper()} STRESS</div>
            <div class="result-desc">{desc}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Probabilitas per Kategori**")
        for label, css_bar, p in [("Low","bar-low",p_low),("Medium","bar-medium",p_med),("High","bar-high",p_high)]:
            pct = int(p * 100)
            st.markdown(f"""
            <div class="prob-label"><span>{label}</span><span>{pct}%</span></div>
            <div class="prob-bar-bg">
                <div class="prob-bar-fill {css_bar}" style="width:{pct}%;"></div>
            </div>""", unsafe_allow_html=True)

        st.markdown(f"""
        <div class="info-box">
            <p><b>Kategori Usia:</b> {age_cat} &nbsp;|&nbsp;
               <b>Rule Cocok:</b> {rule_id if rule_id else "Tidak ada rule yang persis cocok"} &nbsp;|&nbsp;
               <b>Label Rule:</b> {rule_label if rule_label else "-"}</p>
        </div>""", unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        with st.expander("📋 Lihat ringkasan input"):
            summary = {
                "Nama": display_name, "Usia": f"{age} th ({age_cat})",
                "Jenis Kelamin": gender, "Durasi Tidur": f"{sleep_dur} jam",
                "Aktivitas Fisik": {0:"Tidak Ada",1:"Ringan",2:"Sedang",3:"Berat"}[physical_act],
                "Screen Time": f"{screen_time} jam",
                "Alkohol": {0:"Tidak",1:"Kadang-kadang",2:"Sering"}[alcohol],
                "Merokok": smoking, "Jam Kerja": f"{work_hours} jam",
                "Interaksi Sosial": {1:"Sangat Rendah",2:"Rendah",3:"Sedang",4:"Tinggi",5:"Sangat Tinggi"}[social],
                "Meditasi": meditation,
            }
            st.table(pd.DataFrame(summary.items(), columns=["Parameter", "Nilai"]))


# ══════════════════════════════════════════════════════════════════════════════
#  ROUTER
# ══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "home":
    page_home()
else:
    page_test()
