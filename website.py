import streamlit as st
import cv2
import numpy as np
import joblib
from PIL import Image
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew, kurtosis
from scipy.stats import entropy

st.set_page_config(
    page_title="Klasifikasi Mutu Telur",
    page_icon="🥚",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800;900&family=Poppins:wght@400;500;600;700;800&display=swap');

/* ─── RESET FONT ─── */
*, *::before, *::after {
    font-family: 'Nunito', sans-serif !important;
    box-sizing: border-box;
}

/* ─── BACKGROUND GRADIENT TERANG ─── */
html, body, .stApp {
    background: transparent !important;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg,
        #fdf2f8 0%,
        #fce7f3 15%,
        #f3e8ff 30%,
        #ede9fe 45%,
        #dbeafe 60%,
        #e0f2fe 75%,
        #f0fdf4 100%
    ) !important;
    background-attachment: fixed !important;
    min-height: 100vh !important;
}

[data-testid="stAppViewContainer"] > section,
[data-testid="stAppViewContainer"] > div,
[data-testid="stHeader"],
.main, .main > div,
[data-testid="block-container"] {
    background: transparent !important;
}

/* ─── HIDE STREAMLIT UI ─── */
#MainMenu, footer, header,
[data-testid="stToolbar"],
[data-testid="stDecoration"] {
    visibility: hidden !important;
    height: 0 !important;
}

/* ─── BLOCK CONTAINER ─── */
[data-testid="block-container"] {
    padding: 0.8rem 2rem 1.5rem 2rem !important;
    max-width: 100% !important;
}

/* ─── SIDEBAR - DIPERBAIKI DENGAN LATAR TERANG ─── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg,
        #e0e7ff 0%,
        #c7d2fe 30%,
        #a5b4fc 60%,
        #818cf8 100%
    ) !important;
    border-right: 2px solid rgba(79, 70, 229, 0.2) !important;
    box-shadow: 4px 0 20px rgba(79, 70, 229, 0.15) !important;
}

[data-testid="stSidebar"] > div { 
    background: transparent !important;
    padding: 1.5rem 1.2rem !important;
}

/* ─── SIDEBAR TEXT - WARNA GELAP AGAR KENTARA ─── */
[data-testid="stSidebar"] * { 
    color: #1e1b4b !important; 
}

.sb-brand {
    display: flex; 
    align-items: center; 
    gap: 12px;
    margin-bottom: 24px; 
    padding-bottom: 16px;
    border-bottom: 3px solid rgba(79, 70, 229, 0.3);
}
.sb-icon { 
    font-size: 32px; 
}
.sb-name {
    font-family: 'Poppins', sans-serif !important;
    font-size: 22px; 
    font-weight: 900; 
    color: #1e1b4b !important;
    letter-spacing: -0.5px;
}
.sb-tag { 
    font-size: 10px; 
    color: #4f46e5 !important; 
    letter-spacing: 1.5px; 
    text-transform: uppercase; 
    font-weight: 700;
    background: rgba(255,255,255,0.5);
    padding: 2px 10px;
    border-radius: 100px;
    display: inline-block;
}

.sb-sec { 
    margin-bottom: 24px; 
}
.sb-sec-ttl {
    font-size: 11px; 
    letter-spacing: 2.5px; 
    text-transform: uppercase;
    color: #3730a3 !important; 
    font-weight: 800; 
    margin-bottom: 12px;
    padding-bottom: 8px; 
    border-bottom: 2px solid rgba(79, 70, 229, 0.2);
}

.sb-item { 
    display: flex; 
    align-items: flex-start; 
    gap: 10px; 
    margin-bottom: 10px;
    padding: 10px 14px;
    border-radius: 10px;
    background: rgba(255,255,255,0.6);
    border: 1px solid rgba(255,255,255,0.8);
    backdrop-filter: blur(5px);
    transition: all 0.3s;
}
.sb-item:hover {
    background: rgba(255,255,255,0.85);
    transform: translateX(4px);
    box-shadow: 0 4px 12px rgba(79, 70, 229, 0.15);
}
.sb-item-ico { 
    font-size: 18px; 
    margin-top: 1px; 
    flex-shrink: 0; 
}
.sb-item-txt { 
    font-size: 13px; 
    color: #1e1b4b !important; 
    line-height: 1.5; 
}
.sb-item-txt b { 
    color: #312e81 !important; 
    display: block; 
    margin-bottom: 2px; 
    font-weight: 800; 
    font-size: 14px;
}
.sb-item-txt span {
    color: #4f46e5 !important;
    font-size: 12px;
    font-weight: 600;
}

/* ─── SIDEBAR MUTU ─── */
.sb-mutu-grid { 
    display: grid; 
    gap: 8px; 
}
.sb-m-item {
    border-radius: 10px; 
    padding: 12px 14px; 
    border: 2px solid;
    display: flex; 
    align-items: center; 
    gap: 12px;
    transition: all 0.3s;
    background: rgba(255,255,255,0.6);
    backdrop-filter: blur(5px);
}
.sb-m-item:hover {
    transform: scale(1.02);
    box-shadow: 0 4px 16px rgba(0,0,0,0.1);
}
.sb-m1 { 
    border-color: #10b981; 
    background: rgba(16, 185, 129, 0.15);
}
.sb-m2 { 
    border-color: #f59e0b; 
    background: rgba(245, 158, 11, 0.15);
}
.sb-m3 { 
    border-color: #ef4444; 
    background: rgba(239, 68, 68, 0.15);
}
.sb-dot { 
    width: 12px; 
    height: 12px; 
    border-radius: 50%; 
    flex-shrink: 0; 
    border: 2px solid rgba(255,255,255,0.5);
}
.d1 { 
    background: #10b981; 
    box-shadow: 0 0 16px rgba(16, 185, 129, 0.4); 
}
.d2 { 
    background: #f59e0b; 
    box-shadow: 0 0 16px rgba(245, 158, 11, 0.4); 
}
.d3 { 
    background: #ef4444; 
    box-shadow: 0 0 16px rgba(239, 68, 68, 0.4); 
}
.sb-mg { 
    font-size: 15px; 
    font-weight: 800; 
    color: #1e1b4b !important; 
}
.sb-md { 
    font-size: 11px; 
    color: #4f46e5 !important; 
    font-weight: 600;
}

/* ─── HERO ─── */
.hero {
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 40%, #db2777 80%, #f59e0b 100%);
    border-radius: 20px;
    padding: 22px 30px;
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 8px 32px rgba(79,70,229,0.25);
}
.hero-left { flex: 1; }
.hero-tag {
    display: inline-block;
    background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.35);
    border-radius: 100px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    color: #fff;
    padding: 3px 14px;
    margin-bottom: 10px;
}
.hero-title {
    font-family: 'Poppins', sans-serif !important;
    font-size: 32px;
    font-weight: 800;
    color: #fff;
    line-height: 1.15;
    margin: 0 0 6px 0;
    letter-spacing: -0.5px;
}
.hero-sub {
    font-size: 13px;
    color: rgba(255,255,255,0.75);
    font-weight: 500;
    margin: 0;
    line-height: 1.5;
}
.hero-right {
    font-size: 64px;
    line-height: 1;
    margin-left: 20px;
    flex-shrink: 0;
    filter: drop-shadow(0 4px 8px rgba(0,0,0,0.2));
}

/* ─── STAT MINI CARDS ─── */
.stats-row {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 16px;
}
.stat-card {
    background: rgba(255,255,255,0.9);
    backdrop-filter: blur(10px);
    border-radius: 14px;
    padding: 12px 10px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border: 1px solid rgba(255,255,255,0.9);
}
.stat-n {
    font-family: 'Poppins', sans-serif !important;
    font-size: 28px;
    font-weight: 900;
    line-height: 1;
    margin-bottom: 3px;
}
.stat-n.n1 { background: linear-gradient(135deg,#4f46e5,#7c3aed); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }
.stat-n.n2 { background: linear-gradient(135deg,#0ea5e9,#06b6d4); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }
.stat-n.n3 { background: linear-gradient(135deg,#f59e0b,#ef4444); -webkit-background-clip:text; -webkit-text-fill-color:transparent; background-clip:text; }
.stat-l {
    font-size: 11px;
    font-weight: 800;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #1e293b;
}

/* ─── CARD ─── */
.card {
    background: rgba(255,255,255,0.92);
    backdrop-filter: blur(12px);
    border-radius: 18px;
    padding: 18px 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    border: 1px solid rgba(255,255,255,0.9);
    position: relative;
    overflow: hidden;
    height: 100%;
}
.card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #0ea5e9, #10b981);
}
.card-title {
    font-family: 'Poppins', sans-serif !important;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #1e293b;
    margin-bottom: 12px;
}

/* ─── FILE UPLOADER ─── */
[data-testid="stFileUploader"] {
    background: transparent !important;
}
[data-testid="stFileUploader"] > div {
    border: 2px dashed rgba(99, 102, 241, 0.4) !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,0.6) !important;
    transition: all 0.2s !important;
    padding: 16px !important;
}
[data-testid="stFileUploader"] > div:hover {
    border-color: #6366f1 !important;
    background: rgba(238, 242, 255, 0.8) !important;
}
[data-testid="stFileUploader"] label {
    color: #4f46e5 !important;
    font-weight: 700 !important;
    font-size: 14px !important;
}
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] p {
    color: #475569 !important;
    font-size: 12px !important;
    font-weight: 600 !important;
}

/* ─── BUTTON ─── */
.stButton > button {
    width: 100% !important;
    background: linear-gradient(135deg, #4f46e5 0%, #7c3aed 50%, #db2777 100%) !important;
    color: #fff !important;
    font-weight: 800 !important;
    font-size: 14px !important;
    border: none !important;
    border-radius: 12px !important;
    padding: 13px 0 !important;
    letter-spacing: 0.3px !important;
    box-shadow: 0 4px 18px rgba(79,70,229,0.35) !important;
    transition: all 0.2s !important;
    margin-top: 10px !important;
}
.stButton > button:hover {
    box-shadow: 0 8px 28px rgba(79,70,229,0.5) !important;
    transform: translateY(-2px) !important;
    filter: brightness(1.08) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* ─── IMAGE ─── */
[data-testid="stImage"] img {
    border-radius: 12px !important;
    box-shadow: 0 4px 16px rgba(0,0,0,0.08) !important;
    max-height: 350px !important;
    width: 100% !important;
    object-fit: contain !important;
}

/* ─── RESULT BADGE ─── */
.rbadge {
    display: flex; align-items: center; gap: 16px;
    padding: 18px 22px; border-radius: 16px; border: 2px solid;
    margin-top: 14px;
    animation: fsu 0.5s cubic-bezier(.22,.68,0,1.2) both;
}
@keyframes fsu {
    from { opacity:0; transform:translateY(14px); }
    to   { opacity:1; transform:translateY(0); }
}
.rb1 { background: rgba(209, 250, 229, 0.9); border-color: #34d399; }
.rb2 { background: rgba(254, 243, 199, 0.9); border-color: #f59e0b; }
.rb3 { background: rgba(254, 226, 226, 0.9); border-color: #f87171; }
.bico { font-size: 38px; line-height: 1; flex-shrink: 0; }
.bgrade {
    font-family: 'Poppins', sans-serif !important;
    font-size: 20px; font-weight: 800; line-height: 1.1; margin-bottom: 3px;
}
.bdesc { font-size: 12px; font-weight: 600; opacity: 0.75; }
.c1 { color: #065f46; }
.c2 { color: #78350f; }
.c3 { color: #7f1d1d; }

/* ─── FEATURE TABLE ─── */
.ftable {
    border-radius: 12px; 
    overflow: hidden;
    border: 2px solid #e2e8f0;
    margin-top: 10px;
    max-height: 400px;
    overflow-y: auto;
}
.ftable::-webkit-scrollbar {
    width: 6px;
}
.ftable::-webkit-scrollbar-track {
    background: #f1f5f9;
}
.ftable::-webkit-scrollbar-thumb {
    background: #6366f1;
    border-radius: 10px;
}
.frow {
    display: flex; 
    justify-content: space-between; 
    align-items: center;
    padding: 10px 16px;
    font-size: 13px;
    border-bottom: 1px solid #e2e8f0;
}
.frow:nth-child(odd) { 
    background: #f8fafc; 
}
.frow:nth-child(even) { 
    background: #ffffff; 
}
.frow:last-child { 
    border-bottom: none; 
}
.fname { 
    color: #0f172a; 
    font-weight: 700; 
    font-size: 13px;
}
.fval {
    font-family: 'Poppins', sans-serif !important;
    font-size: 13px; 
    font-weight: 800;
    color: #4f46e5;
    background: rgba(79, 70, 229, 0.1);
    padding: 2px 12px;
    border-radius: 6px;
    border: 1px solid rgba(79, 70, 229, 0.2);
}

/* ─── FOOTER ─── */
.footer {
    text-align: center; font-size: 12px; margin-top: 20px;
    color: #475569; letter-spacing: 0.5px;
    font-weight: 600;
}

/* ─── Streamlit caption & spinner ─── */
[data-testid="caption"] { color: #475569 !important; font-size: 12px !important; font-weight: 600 !important; }
.stSpinner > div { border-top-color: #6366f1 !important; }

/* ─── PLACEHOLDER TEXT ─── */
.placeholder-text {
    color: #475569;
    font-weight: 700;
    font-size: 14px;
}
.placeholder-sub {
    color: #94a3b8;
    font-weight: 600;
    font-size: 12px;
}

/* ─── RESPONSIVE ─── */
@media (max-width: 768px) {
    [data-testid="block-container"] {
        padding: 0.5rem 0.8rem 1rem 0.8rem !important;
    }
    .hero-title {
        font-size: 24px !important;
    }
    .hero-right {
        font-size: 40px !important;
    }
    .stats-row {
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
    }
    .stat-n {
        font-size: 22px !important;
    }
}
</style>
""", unsafe_allow_html=True)

# ── LOAD MODEL ──────────────────────────────────────────────
model         = joblib.load("model_telur.pkl")
label_encoder = joblib.load("label_encoder.pkl")
scaler        = joblib.load("scaler.pkl")

# ── FEATURE EXTRACTION ─────────────────────────────────────
def ekstraksi_hsv(img_bgr):
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:,:,0], hsv[:,:,1], hsv[:,:,2]
    return [np.mean(H), np.mean(S), np.mean(V), np.std(H), np.std(S), np.std(V)]

def ekstraksi_g1(img_bgr):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    hist = cv2.calcHist([gray],[0],None,[256],[0,256]).flatten()
    hist_norm = hist / hist.sum()
    return [np.mean(gray), np.var(gray), skew(gray.flatten()),
            kurtosis(gray.flatten()), entropy(hist_norm + 1e-10)]

def ekstraksi_g2(img_bgr):
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    gray_sc = (gray // 4).astype(np.uint8)
    glcm = graycomatrix(gray_sc, distances=[1], angles=[0],
                        levels=64, symmetric=True, normed=True)
    return [
        graycoprops(glcm,'ASM')[0,0],
        graycoprops(glcm,'contrast')[0,0],
        graycoprops(glcm,'correlation')[0,0],
        graycoprops(glcm,'energy')[0,0],
        graycoprops(glcm,'homogeneity')[0,0],
        -np.sum(glcm * np.log2(glcm + 1e-10))
    ]

def prediksi_telur(image):
    img_bgr = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    fitur   = ekstraksi_hsv(img_bgr) + ekstraksi_g1(img_bgr) + ekstraksi_g2(img_bgr)
    fitur_s = scaler.transform(np.array(fitur).reshape(1,-1))
    pred    = model.predict(fitur_s)
    return label_encoder.inverse_transform(pred)[0], fitur

# ── SIDEBAR ────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sb-brand">
        <div class="sb-icon">🥚</div>
        <div>
            <div class="sb-name">EggGrade AI</div>
            <div class="sb-tag">v2.0 · Research Build</div>
        </div>
    </div>
    <div class="sb-sec">
        <div class="sb-sec-ttl">Metode Ekstraksi</div>
        <div class="sb-item">
            <div class="sb-item-ico">🎨</div>
            <div class="sb-item-txt">
                <b>HSV Color Feature</b>
                <span>Mean & Std — H, S, V (6 fitur)</span>
            </div>
        </div>
        <div class="sb-item">
            <div class="sb-item-ico">📊</div>
            <div class="sb-item-txt">
                <b>Statistik Grayscale</b>
                <span>Mean, Var, Skew, Kurt, Entropy (5 fitur)</span>
            </div>
        </div>
        <div class="sb-item">
            <div class="sb-item-ico">🔲</div>
            <div class="sb-item-txt">
                <b>GLCM Tekstur</b>
                <span>ASM, Contrast, Corr, Energy, IDM, Entropy (6 fitur)</span>
            </div>
        </div>
    </div>
    <div class="sb-sec">
        <div class="sb-sec-ttl">Kelas Output</div>
        <div class="sb-mutu-grid">
            <div class="sb-m-item sb-m1">
                <div class="sb-dot d1"></div>
                <div>
                    <div class="sb-mg">Mutu 1</div>
                    <div class="sb-md">Kualitas Sangat Baik</div>
                </div>
            </div>
            <div class="sb-m-item sb-m2">
                <div class="sb-dot d2"></div>
                <div>
                    <div class="sb-mg">Mutu 2</div>
                    <div class="sb-md">Kualitas Sedang</div>
                </div>
            </div>
            <div class="sb-m-item sb-m3">
                <div class="sb-dot d3"></div>
                <div>
                    <div class="sb-mg">Mutu 3</div>
                    <div class="sb-md">Kualitas Rendah</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ── HERO ───────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-left">
        <div class="hero-tag">Machine Learning . Ensamble Learning</div>
        <div class="hero-title">Sistem Klasifikasi<br>Mutu Telur Berbasis AI</div>
        <div class="hero-sub">Deteksi kualitas telur otomatis menggunakan fitur warna HSV &amp; tekstur GLCM.</div>
    </div>
    <div class="hero-right">🥚</div>
</div>
""", unsafe_allow_html=True)

# ── STAT CARDS ─────────────────────────────────────────────
st.markdown("""
<div class="stats-row">
    <div class="stat-card"><div class="stat-n n1">17</div><div class="stat-l">Total Fitur</div></div>
    <div class="stat-card"><div class="stat-n n2">3</div><div class="stat-l">Kelas Mutu</div></div>
    <div class="stat-card"><div class="stat-n n3">ML</div><div class="stat-l">Metode AI</div></div>
</div>
""", unsafe_allow_html=True)

# ── MAIN CONTENT ───────────────────────────────────────────
# State untuk menyimpan hasil prediksi
if 'hasil_prediksi' not in st.session_state:
    st.session_state.hasil_prediksi = None
if 'fitur_prediksi' not in st.session_state:
    st.session_state.fitur_prediksi = None

# ── TWO COLUMN LAYOUT ─────────────────────────────────────
col_kiri, col_kanan = st.columns([1.1, 0.9], gap="medium")

with col_kiri:
    uploaded_file = st.file_uploader(
        "📤 Upload Gambar Telur",
        type=["jpg","jpeg","png"],
        label_visibility="visible"
    )
    
    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, caption="Preview Gambar", use_container_width=True)
        
        # Tombol Analisis
        if st.button("🔍  Analisis & Prediksi Mutu", key="predict_btn"):
            with st.spinner("Mengekstraksi fitur dan memprediksi…"):
                hasil, fitur_raw = prediksi_telur(image)
                st.session_state.hasil_prediksi = hasil
                st.session_state.fitur_prediksi = fitur_raw

# ── KOLOM KANAN ────────────────────────────────────────────
with col_kanan:
    # Tampilkan hasil prediksi jika ada
    if st.session_state.hasil_prediksi is not None:
        hasil = st.session_state.hasil_prediksi
        fitur_raw = st.session_state.fitur_prediksi
        
        if hasil == "Mutu1":
            bc,ico,grade,desc,cc = "rb1","✅","Mutu 1 — Grade A","Kualitas Sangat Baik","c1"
        elif hasil == "Mutu2":
            bc,ico,grade,desc,cc = "rb2","⚠️","Mutu 2 — Grade B","Kualitas Sedang","c2"
        else:
            bc,ico,grade,desc,cc = "rb3","❌","Mutu 3 — Grade C","Kualitas Rendah","c3"

        st.markdown(f"""
        <div class="card" style="margin-bottom:16px;">
            <div class="card-title">🎯 Hasil Prediksi</div>
            <div class="rbadge {bc}">
                <div class="bico">{ico}</div>
                <div>
                    <div class="bgrade {cc}">{grade}</div>
                    <div class="bdesc {cc}">{desc}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Tabel fitur
        feat_names = [
            "HSV Mean H","HSV Mean S","HSV Mean V",
            "HSV Std H","HSV Std S","HSV Std V",
            "Grayscale Mean","Grayscale Variance","Grayscale Skewness","Grayscale Kurtosis","Grayscale Entropy",
            "GLCM ASM","GLCM Contrast","GLCM Correlation","GLCM Energy","GLCM IDM","GLCM Entropy"
        ]
        rows_html = "".join([
            f'<div class="frow"><span class="fname">{n}</span>'
            f'<span class="fval">{v:.6f}</span></div>'
            for n, v in zip(feat_names, fitur_raw)
        ])
        
        st.markdown(f"""
        <div class="card">
            <div class="card-title">📋 Nilai Fitur Terdeteksi</div>
            <div class="ftable">{rows_html}</div>
        </div>
        """, unsafe_allow_html=True)
    
    else:
        # Tampilan placeholder saat belum ada prediksi
        st.markdown("""
        <div class="card" style="display:flex;flex-direction:column;
             justify-content:center;align-items:center;gap:12px;min-height:400px;">
            <div style="font-size:64px;opacity:0.2;">🥚</div>
            <div style="color:#1e293b;font-size:15px;font-weight:700;text-align:center;line-height:1.8;">
                Upload gambar telur<br>dan klik tombol analisis
            </div>
            <div style="color:#94a3b8;font-size:13px;font-weight:600;text-align:center;">
                Hasil prediksi akan muncul di sini
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── FOOTER ─────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    🥚 EggGrade AI · Dikembangkan untuk Keperluan Riset &amp; Akademik
</div>
""", unsafe_allow_html=True)