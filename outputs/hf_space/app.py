import os
import re
import inspect
import time
import json
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
import torch
from transformers import pipeline
from wordcloud import WordCloud

BASE_DIR = Path(__file__).resolve().parent
MODEL_ID = os.getenv("MODEL_ID", str((BASE_DIR.parent / "models" / "best").resolve()))
DEFAULT_CSV_PATH = BASE_DIR.parent / "balanced_training_data.csv"
DEFAULT_XLSX_PATH = BASE_DIR.parent / "Lemon8_Olah_Data_Cleaned_LLM.xlsx"
TARGET_LABELS = ["AI Scanning", "Skin Detection", "Face Recognition"]

COLOR_MAP = {
    "AI Scanning": "#ff7a18",
    "Skin Detection": "#00a896",
    "Face Recognition": "#4361ee",
    "Unknown": "#9ca3af",
}

STOPWORDS_ID = {
    "yang",
    "dan",
    "untuk",
    "dengan",
    "atau",
    "ini",
    "itu",
    "di",
    "ke",
    "dari",
    "karena",
    "jadi",
    "aku",
    "saya",
    "kami",
    "kita",
    "kamu",
    "nya",
    "aja",
    "banget",
    "bgt",
    "banyak",
    "bgt",
    "bangett",
    "ga",
    "gak",
    "nggak",
    "enggak",
    "kalo",
    "kalau",
    "buat",
    "sih",
    "deh",
    "yg",
    "nyaa",
    "dalam",
    "lebih",
    "juga",
    "bisa",
    "ada",
    "app",
    "apk",
    "aplikasi",
    "aplikasinya",
    "lemon",
    "lemon8",
    "dll",
    "pokoknya",
    "sangat",
    "bagus",
    "baguss",
    "membantu",
    "suka",
    "tau",
    "tentang",
    "kalian",
    "masih",
    "disini",
    "hal",
    "lagi",
    "semua",
    "cara",
    "apa",
    "mau",
    "baru",
    "cari",
    "nyari",
    "keren",
    "bener",
    "sekali",
    "tapi",
    "sama",
    "tidak",
    "harus",
    "masalah",
    "pake",
    "pakai",
    "download",
    "belajar",
    "mencari",
    "utk",
    "ttg",
    "bgtt",
    "the",
    "best",
    "ever",
    "downloaded",
    "good",
    "very",
    "please",
    "pls",
    "want",
    "dulu",
    "terus",
    "masak",
    "masakan",
    "resep",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z]{3,}")
ALLOWED_UNIGRAMS = {
    "skincare",
    "kulit",
    "wajah",
    "jerawat",
    "skintone",
    "makeup",
    "outfit",
    "akun",
    "tiktok",
    "fitur",
    "scan",
    "deteksi",
    "analisa",
    "rekomendasi",
    "inspirasi",
}
_clf = None
_model_ready = False
_model_ready_message = "Model belum di-load."
_eval_cache = {}
THEME = gr.themes.Soft(primary_hue="orange", neutral_hue="slate")

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

.gradio-container {
  font-family: 'Space Grotesk', sans-serif !important;
  background:
    radial-gradient(circle at 12% 15%, #fff0b9 0%, transparent 30%),
    radial-gradient(circle at 88% 12%, #ffd4e5 0%, transparent 28%),
    radial-gradient(circle at 18% 86%, #c9f2e8 0%, transparent 26%),
    #f9fbff;
}

#hero {
  background: linear-gradient(135deg, #ffd84d 0%, #ff9e2c 45%, #ff5f6d 100%);
  border-radius: 24px;
  padding: 14px 18px;
  border: 1px solid rgba(255, 255, 255, 0.55);
  box-shadow: 0 20px 50px rgba(255, 126, 29, 0.18);
  align-items: center;
}

#hero-title {
  font-size: 28px;
  font-weight: 700;
  margin: 0;
  color: #151515;
}

#hero-sub {
  margin-top: 6px;
  margin-bottom: 0;
  color: #1f2937;
  font-size: 14px;
}

#logo-box img {
  border-radius: 14px !important;
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.18);
}

.kpi-grid {
  display: grid;
  grid-template-columns: repeat(4, minmax(140px, 1fr));
  gap: 12px;
}

.kpi-card {
  background: rgba(255, 255, 255, 0.85);
  border: 1px solid rgba(17, 24, 39, 0.07);
  border-radius: 16px;
  padding: 12px;
  box-shadow: 0 10px 30px rgba(17, 24, 39, 0.08);
}

.kpi-label {
  font-size: 12px;
  color: #475569;
  margin-bottom: 6px;
}

.kpi-value {
  font-size: 24px;
  font-weight: 700;
  color: #0f172a;
  line-height: 1.1;
}

.kpi-meta {
  margin-top: 4px;
  font-size: 12px;
  color: #334155;
}
"""


def find_logo_path():
    candidates = [
        BASE_DIR / "lemon 8 logo.png",
        BASE_DIR.parent / "lemon 8 logo.png",
        BASE_DIR / "assets" / "lemon 8 logo.png",
        BASE_DIR.parent / "outputs" / "hf_space" / "lemon 8 logo.png",
    ]
    for path in candidates:
        if path.exists():
            return str(path)
    for ext in ("*.png", "*.jpg", "*.jpeg"):
        for path in BASE_DIR.parent.glob(ext):
            if "lemon" in path.name.lower() and "logo" in path.name.lower():
                return str(path)
    return None


LOGO_PATH = find_logo_path()


def get_classifier():
    global _clf, _model_ready, _model_ready_message
    if _clf is None:
        t0 = time.time()
        use_gpu = torch.cuda.is_available()
        model_kwargs = {}
        if use_gpu:
            model_kwargs["dtype"] = torch.float16
        _clf = pipeline(
            "text-classification",
            model=MODEL_ID,
            tokenizer=MODEL_ID,
            device=0 if use_gpu else -1,
            model_kwargs=model_kwargs,
        )
        _model_ready = True
        _model_ready_message = f"Model loaded ({'GPU' if use_gpu else 'CPU'}) in {time.time() - t0:.1f}s."
    return _clf


def preload_classifier():
    global _model_ready_message
    try:
        clf = get_classifier()
        _ = clf("tes cepat", truncation=True, max_length=32)
        return _model_ready_message + " Warmup done."
    except Exception as exc:
        _model_ready_message = f"Model preload warning: {exc}"
        return _model_ready_message


def model_status_text():
    return f"Model status: `{_model_ready_message}`"


def normalize_text(text):
    text = "" if pd.isna(text) else str(text)
    text = text.replace("\n", " ").replace("\r", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def resolve_data_path(uploaded_file):
    if uploaded_file:
        if isinstance(uploaded_file, str):
            return Path(uploaded_file)
        if hasattr(uploaded_file, "name"):
            return Path(uploaded_file.name)
    if DEFAULT_XLSX_PATH.exists():
        return DEFAULT_XLSX_PATH
    if DEFAULT_CSV_PATH.exists():
        return DEFAULT_CSV_PATH
    return None


def load_dashboard_df(uploaded_file):
    data_path = resolve_data_path(uploaded_file)
    if data_path is None or not data_path.exists():
        raise FileNotFoundError("File data tidak ditemukan. Upload CSV/XLSX dulu.")

    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix.lower() in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(data_path)
        if "3 Fitur" in xl.sheet_names:
            preferred_sheets = ["3 Fitur"]
        else:
            preferred_sheets = xl.sheet_names

        frames = []
        for sheet in preferred_sheets:
            sheet_df = pd.read_excel(data_path, sheet_name=sheet)
            if "content" in sheet_df.columns:
                sheet_df["sheet_name"] = sheet
                frames.append(sheet_df)
        if not frames:
            raise ValueError("Tidak ada sheet dengan kolom 'content'.")
        df = pd.concat(frames, ignore_index=True)
    else:
        raise ValueError("Format file harus CSV atau XLSX.")

    for col in ["content", "aspect", "score", "at"]:
        if col not in df.columns:
            df[col] = np.nan

    df["content"] = df["content"].map(normalize_text)
    df = df[df["content"] != ""].copy()

    df["aspect"] = df["aspect"].fillna("Unknown").map(normalize_text)
    df.loc[df["aspect"] == "", "aspect"] = "Unknown"

    df["score"] = pd.to_numeric(df["score"], errors="coerce")
    df["at"] = pd.to_datetime(df["at"], errors="coerce")
    return df, data_path


def tokenize_for_vectorizer(text):
    text = normalize_text(text).lower()
    tokens = TOKEN_PATTERN.findall(text)
    return [tok for tok in tokens if tok not in STOPWORDS_ID]


def empty_plotly(message):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color="#475569"),
    )
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(template="plotly_white", margin=dict(l=20, r=20, t=50, b=20))
    return fig


def empty_matplotlib(message):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.axis("off")
    ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12)
    fig.tight_layout()
    return fig


def build_theme_table(df_view, top_n):
    docs = df_view["content"].astype(str).tolist()
    n_docs = len(docs)
    if n_docs < 5:
        return pd.DataFrame(), None

    min_df = max(2, int(0.01 * n_docs))
    if n_docs < 150:
        min_df = 2

    vectorizer = CountVectorizer(
        tokenizer=tokenize_for_vectorizer,
        preprocessor=None,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 3),
        min_df=min_df,
        max_df=0.55,
    )

    try:
        X = vectorizer.fit_transform(docs)
    except ValueError:
        return pd.DataFrame(), None

    terms = np.array(vectorizer.get_feature_names_out())
    doc_freq = np.asarray((X > 0).sum(axis=0)).ravel()
    mention_pct = doc_freq / n_docs * 100
    term_len = np.array([term.count(" ") + 1 for term in terms])
    salience = mention_pct * np.where(term_len == 1, 0.28, 1 + 0.9 * (term_len - 1))

    theme_df = pd.DataFrame(
        {
            "feature_idx": np.arange(len(terms)),
            "term": terms,
            "doc_freq": doc_freq,
            "mention_pct": mention_pct,
            "term_len": term_len,
            "salience": salience,
        }
    )

    theme_df = theme_df[theme_df["doc_freq"] >= min_df].copy()
    theme_df["is_actionable"] = (theme_df["term_len"] >= 2) | (theme_df["term"].isin(ALLOWED_UNIGRAMS))
    actionable_df = theme_df[theme_df["is_actionable"]].copy()
    if len(actionable_df) >= max(int(top_n), 10):
        theme_df = actionable_df
    theme_df = theme_df.sort_values("salience", ascending=False).reset_index(drop=True)
    return theme_df.head(max(int(top_n) * 3, 20)), X


def compute_sentiment_tables(df_view, theme_df, X, top_n):
    if theme_df.empty or X is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "score_unavailable"

    valid_score_mask = df_view["score"].notna()
    if valid_score_mask.sum() < 20:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "score_unavailable"

    score_series = df_view["score"].copy()
    pos_mask = score_series >= 4
    neg_threshold = 2 if (score_series <= 2).sum() >= 10 else 3
    neg_mask = score_series <= neg_threshold

    if pos_mask.sum() < 5 or neg_mask.sum() < 5:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), "score_unavailable"

    X_bin = (X > 0).astype(int)
    pos_docs = float(pos_mask.sum())
    neg_docs = float(neg_mask.sum())

    pos_freq_all = np.asarray(X_bin[pos_mask.values].sum(axis=0)).ravel()
    neg_freq_all = np.asarray(X_bin[neg_mask.values].sum(axis=0)).ravel()

    eps = 1e-6
    temp = theme_df.copy()
    idx = temp["feature_idx"].to_numpy()
    temp["pos_rate"] = pos_freq_all[idx] / pos_docs
    temp["neg_rate"] = neg_freq_all[idx] / neg_docs
    temp["neg_share_pct"] = (neg_freq_all[idx] / (pos_freq_all[idx] + neg_freq_all[idx] + eps)) * 100
    business_weight = np.where(temp["term_len"] == 1, 0.4, 1.3)
    temp["driver_score"] = (temp["pos_rate"] - temp["neg_rate"]) * temp["mention_pct"] * business_weight
    temp["pain_score"] = (temp["neg_rate"] - temp["pos_rate"]) * temp["mention_pct"] * business_weight
    temp["opportunity_score"] = (
        temp["mention_pct"]
        * (temp["neg_share_pct"] / 100.0)
        * np.maximum(temp["neg_rate"] - temp["pos_rate"] + 0.02, 0)
        * business_weight
    )

    min_support = max(3, int(0.01 * len(df_view)))
    temp = temp[temp["doc_freq"] >= min_support].copy()
    temp["is_actionable"] = (temp["term_len"] >= 2) | (temp["term"].isin(ALLOWED_UNIGRAMS))
    filtered_temp = temp[temp["is_actionable"]].copy()
    if len(filtered_temp) >= max(int(top_n), 8):
        temp = filtered_temp

    drivers = temp[temp["driver_score"] > 0].sort_values("driver_score", ascending=False).head(int(top_n))
    pains = temp[temp["pain_score"] > 0].sort_values("pain_score", ascending=False).head(int(top_n))
    opp = temp[temp["opportunity_score"] > 0].sort_values("opportunity_score", ascending=False).head(int(top_n))
    return drivers, pains, opp, "score_available"


def plot_label_distribution(df_all):
    counts = df_all["aspect"].value_counts().reset_index()
    counts.columns = ["aspect", "count"]
    if counts.empty:
        return empty_plotly("Data kosong.")

    fig = px.pie(
        counts,
        names="aspect",
        values="count",
        hole=0.62,
        color="aspect",
        color_discrete_map=COLOR_MAP,
    )
    fig.update_layout(
        template="plotly_white",
        title="Distribusi Label Percakapan",
        margin=dict(l=20, r=20, t=60, b=20),
        legend_title_text="Label",
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    return fig


def plot_theme_bar(theme_df, metric_col, title, color):
    if theme_df.empty:
        return empty_plotly(f"Data belum cukup untuk {title.lower()}.")
    temp = theme_df.head(15).sort_values(metric_col, ascending=True)
    fig = px.bar(
        temp,
        x=metric_col,
        y="term",
        orientation="h",
        text=metric_col,
        color_discrete_sequence=[color],
    )
    fig.update_traces(texttemplate="%{text:.2f}", textposition="outside")
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis_title="Skor",
        yaxis_title="Tema",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_opportunity(opp_df):
    if opp_df.empty:
        return empty_plotly("Belum ada sinyal opportunity yang kuat.")
    fig = px.scatter(
        opp_df,
        x="mention_pct",
        y="neg_share_pct",
        size="opportunity_score",
        hover_name="term",
        text="term",
        color="neg_share_pct",
        color_continuous_scale="Reds",
    )
    fig.update_traces(textposition="top center")
    fig.update_layout(
        template="plotly_white",
        title="Opportunity Matrix (Volume x Keluhan)",
        xaxis_title="Mention Rate (%)",
        yaxis_title="Share di Review Negatif (%)",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_timeline(df_view):
    valid = df_view.dropna(subset=["at"]).copy()
    if valid.empty:
        return empty_plotly("Kolom waktu `at` tidak tersedia.")

    trend = valid.groupby([pd.Grouper(key="at", freq="MS"), "aspect"]).size().reset_index(name="count")
    fig = px.area(
        trend,
        x="at",
        y="count",
        color="aspect",
        color_discrete_map=COLOR_MAP,
    )
    fig.update_layout(
        template="plotly_white",
        title="Tren Percakapan per Bulan",
        xaxis_title="Bulan",
        yaxis_title="Jumlah Ulasan",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_theme_wordcloud(theme_df, selected_label):
    if theme_df.empty:
        return empty_matplotlib("Tema tidak cukup untuk wordcloud.")
    top = theme_df.head(80)
    frequencies = {row["term"]: float(row["salience"]) for _, row in top.iterrows()}
    if not frequencies:
        return empty_matplotlib("Tema tidak cukup untuk wordcloud.")

    cloud = WordCloud(
        width=1500,
        height=650,
        background_color="#0f172a",
        colormap="plasma",
        collocations=False,
        max_words=120,
    ).generate_from_frequencies(frequencies)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.imshow(cloud, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(f"Wordcloud Tema Bernilai - {selected_label}", fontsize=14, pad=10)
    fig.tight_layout()
    return fig


def safe_head_terms(df, column_name, top_n=3):
    if df.empty or column_name not in df.columns:
        return []
    return df[column_name].head(top_n).tolist()


def build_kpi_html(df_view, data_path, selected_label, opp_df):
    total_reviews = len(df_view)
    avg_score = df_view["score"].mean() if df_view["score"].notna().any() else np.nan
    low_rate = (
        (df_view["score"] <= 2).mean() * 100
        if df_view["score"].notna().sum() > 0
        else np.nan
    )
    top_opp = opp_df.iloc[0]["term"] if not opp_df.empty else "-"
    top_opp_score = opp_df.iloc[0]["opportunity_score"] if not opp_df.empty else 0.0

    avg_score_text = f"{avg_score:.2f}" if pd.notna(avg_score) else "N/A"
    low_rate_text = f"{low_rate:.1f}%" if pd.notna(low_rate) else "N/A"

    return f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">Total Ulasan</div>
        <div class="kpi-value">{total_reviews:,}</div>
        <div class="kpi-meta">Filter: {selected_label}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Rata-rata Score</div>
        <div class="kpi-value">{avg_score_text}</div>
        <div class="kpi-meta">Berdasarkan kolom score</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Low Rating Rate</div>
        <div class="kpi-value">{low_rate_text}</div>
        <div class="kpi-meta">Score <= 2</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">Top Opportunity Theme</div>
        <div class="kpi-value" style="font-size:18px;">{top_opp}</div>
        <div class="kpi-meta">Opportunity score: {top_opp_score:.3f}</div>
      </div>
    </div>
    <div style="margin-top:8px;font-size:12px;color:#475569;">Sumber data: {data_path}</div>
    """


def build_business_insight(theme_df, drivers, pains, opp_df, score_state):
    top_themes = safe_head_terms(theme_df, "term")
    top_drivers = safe_head_terms(drivers, "term")
    top_pains = safe_head_terms(pains, "term")
    top_opp = safe_head_terms(opp_df, "term", top_n=1)

    lines = ["### Insight Bisnis Otomatis"]
    if top_themes:
        lines.append(f"- Percakapan terbesar saat ini: **{', '.join(top_themes)}**.")

    if score_state == "score_available":
        if top_drivers:
            lines.append(f"- Driver kepuasan utama: **{', '.join(top_drivers)}**.")
        if top_pains:
            lines.append(f"- Pain point paling kuat: **{', '.join(top_pains)}**.")
        if top_opp:
            lines.append(f"- Opportunity prioritas: **{top_opp[0]}**.")

        lines.append("### Action Plan Cepat")
        lines.append(f"1. Perkuat konten high-impact pada tema: **{', '.join(top_drivers[:2]) if top_drivers else 'tema positif utama'}**.")
        lines.append(f"2. Turunkan friction di tema: **{', '.join(top_pains[:2]) if top_pains else 'keluhan tertinggi'}**.")
        lines.append(f"3. Uji campaign/feature messaging untuk: **{top_opp[0] if top_opp else 'tema dengan keluhan tinggi'}**.")
    else:
        lines.append("- Kolom `score` belum cukup kuat, jadi insight driver/pain masih berbasis volume percakapan.")
        lines.append("### Action Plan Cepat")
        lines.append("1. Pastikan kolom `score` terisi untuk analitik prioritas yang lebih tajam.")
        lines.append("2. Fokuskan editorial pada 3 tema teratas untuk pertumbuhan awareness.")
    return "\n".join(lines)


def generate_dashboard(uploaded_file, selected_label, top_n):
    try:
        df_all, data_path = load_dashboard_df(uploaded_file)
    except Exception as exc:
        err = f"### Error\n`{exc}`"
        empty_plot = empty_plotly("Tidak dapat membuat visual.")
        empty_wc = empty_matplotlib("Tidak dapat membuat visual.")
        return "", err, empty_plot, empty_plot, empty_plot, empty_plot, empty_plot, empty_plot, empty_wc

    df_view = df_all.copy()
    if selected_label != "Semua":
        df_view = df_view[df_view["aspect"] == selected_label].copy()

    if df_view.empty:
        empty_plot = empty_plotly("Tidak ada data di filter ini.")
        empty_wc = empty_matplotlib("Tidak ada data di filter ini.")
        return "", "### Data kosong untuk filter ini.", empty_plot, empty_plot, empty_plot, empty_plot, empty_plot, empty_plot, empty_wc

    theme_df, X = build_theme_table(df_view, int(top_n))
    drivers, pains, opp_df, score_state = compute_sentiment_tables(df_view, theme_df, X, int(top_n))

    kpi_html = build_kpi_html(df_view, data_path, selected_label, opp_df)
    insight_md = build_business_insight(theme_df, drivers, pains, opp_df, score_state)

    label_fig = plot_label_distribution(df_all)
    theme_fig = plot_theme_bar(theme_df, "salience", "Tema Dominan (Insight Score)", "#ff7a18")
    driver_fig = plot_theme_bar(drivers, "driver_score", "Delight Drivers (Naikkan Retensi)", "#00a896")
    pain_fig = plot_theme_bar(pains, "pain_score", "Pain Points (Perlu Diperbaiki)", "#ef476f")
    opp_fig = plot_opportunity(opp_df)
    timeline_fig = plot_timeline(df_view)
    wc_fig = plot_theme_wordcloud(theme_df, selected_label)
    return kpi_html, insight_md, label_fig, theme_fig, driver_fig, pain_fig, opp_fig, timeline_fig, wc_fig


def predict_label(text):
    text = normalize_text(text)
    if not text:
        return {"error": "Teks kosong"}
    clf = get_classifier()
    pred = clf(text, truncation=True, max_length=256)[0]
    return {"label": pred["label"], "score": float(pred["score"])}


def resolve_eval_path(uploaded_file):
    if uploaded_file:
        if isinstance(uploaded_file, str):
            return Path(uploaded_file)
        if hasattr(uploaded_file, "name"):
            return Path(uploaded_file.name)
    if DEFAULT_CSV_PATH.exists():
        return DEFAULT_CSV_PATH
    if DEFAULT_XLSX_PATH.exists():
        return DEFAULT_XLSX_PATH
    return None


def load_eval_df(uploaded_file):
    data_path = resolve_eval_path(uploaded_file)
    if data_path is None or not data_path.exists():
        raise FileNotFoundError("File evaluasi tidak ditemukan. Upload CSV/XLSX dulu.")

    if data_path.suffix.lower() == ".csv":
        df = pd.read_csv(data_path)
    elif data_path.suffix.lower() in {".xlsx", ".xls"}:
        xl = pd.ExcelFile(data_path)
        candidate_sheet = "3 Fitur" if "3 Fitur" in xl.sheet_names else xl.sheet_names[0]
        df = pd.read_excel(data_path, sheet_name=candidate_sheet)
    else:
        raise ValueError("Format evaluasi harus CSV atau XLSX.")

    for col in ["content", "aspect"]:
        if col not in df.columns:
            df[col] = np.nan

    df["content"] = df["content"].map(normalize_text)
    df["aspect"] = df["aspect"].map(normalize_text)
    df = df[(df["content"] != "") & (df["aspect"].isin(TARGET_LABELS))].copy()
    return df.reset_index(drop=True), data_path


def get_model_label_order():
    clf = get_classifier()
    label_map = getattr(clf.model.config, "id2label", {})
    if not label_map:
        return TARGET_LABELS

    ordered = []
    for i in range(len(label_map)):
        label = label_map.get(i)
        if label is None:
            label = label_map.get(str(i))
        if label is not None:
            ordered.append(label)

    if not ordered:
        return TARGET_LABELS
    return ordered


def predict_probabilities(texts, labels):
    clf = get_classifier()
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    probs = np.zeros((len(texts), len(labels)), dtype=float)

    if not texts:
        return probs

    outputs = clf(
        texts,
        truncation=True,
        max_length=256,
        top_k=None,
        batch_size=64,
    )

    for i, item in enumerate(outputs):
        rows = item if isinstance(item, list) else [item]
        for row in rows:
            lbl = row.get("label")
            score = float(row.get("score", 0.0))
            if lbl in label_to_idx:
                probs[i, label_to_idx[lbl]] = score
        row_sum = probs[i].sum()
        if row_sum > 0:
            probs[i] /= row_sum
        else:
            probs[i] = 1.0 / len(labels)
    return probs


def load_training_history():
    info_path = BASE_DIR.parent / "best_model_info.json"
    if not info_path.exists():
        return pd.DataFrame(), pd.DataFrame()

    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

    model_dir = Path(info.get("best_model_dir", ""))
    checkpoints_dir = model_dir / "checkpoints"
    if not checkpoints_dir.exists():
        return pd.DataFrame(), pd.DataFrame()

    trainer_states = []
    for p in checkpoints_dir.glob("checkpoint-*/trainer_state.json"):
        match = re.search(r"checkpoint-(\d+)", str(p))
        step = int(match.group(1)) if match else -1
        trainer_states.append((step, p))

    if not trainer_states:
        return pd.DataFrame(), pd.DataFrame()

    trainer_states.sort(key=lambda x: x[0])
    latest_path = trainer_states[-1][1]
    try:
        state = json.loads(latest_path.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame(), pd.DataFrame()

    logs = state.get("log_history", [])
    if not logs:
        return pd.DataFrame(), pd.DataFrame()

    train_rows = []
    eval_rows = []
    for row in logs:
        if "loss" in row and "eval_loss" not in row:
            train_rows.append(
                {
                    "step": row.get("step"),
                    "epoch": row.get("epoch"),
                    "loss": row.get("loss"),
                    "learning_rate": row.get("learning_rate"),
                }
            )
        if "eval_loss" in row:
            eval_rows.append(
                {
                    "step": row.get("step"),
                    "epoch": row.get("epoch"),
                    "eval_loss": row.get("eval_loss"),
                    "eval_accuracy": row.get("eval_accuracy"),
                    "eval_f1_macro": row.get("eval_f1_macro"),
                    "eval_f1_weighted": row.get("eval_f1_weighted"),
                }
            )

    return pd.DataFrame(train_rows), pd.DataFrame(eval_rows)


def plot_confusion_matrix(y_true, y_pred, labels, normalize=False):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    z = cm.astype(float)
    title = "Confusion Matrix (Count)"
    text_fmt = True
    color_scale = "Oranges"
    color_title = "Count"
    if normalize:
        z = z / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        title = "Confusion Matrix (Normalized by True Class)"
        text_fmt = ".2f"
        color_scale = "YlOrRd"
        color_title = "Ratio"
    fig = px.imshow(
        z,
        x=labels,
        y=labels,
        text_auto=text_fmt,
        color_continuous_scale=color_scale,
        aspect="auto",
    )
    fig.update_coloraxes(colorbar_title=color_title)
    fig.update_layout(
        template="plotly_white",
        title=title,
        xaxis_title="Predicted",
        yaxis_title="Actual",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_roc_multiclass(y_true_bin, probs, labels):
    fig = go.Figure()
    for i, label in enumerate(labels):
        if y_true_bin[:, i].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], probs[:, i])
        auc_val = auc(fpr, tpr)
        fig.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"{label} (AUC={auc_val:.3f})",
            )
        )

    fpr_micro, tpr_micro, _ = roc_curve(y_true_bin.ravel(), probs.ravel())
    fig.add_trace(
        go.Scatter(
            x=fpr_micro,
            y=tpr_micro,
            mode="lines",
            line=dict(color="#111827", dash="dash"),
            name=f"Micro-average (AUC={auc(fpr_micro, tpr_micro):.3f})",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line=dict(color="#9ca3af", dash="dot"),
            name="Random",
        )
    )
    fig.update_layout(
        template="plotly_white",
        title="ROC-AUC Curve (Multiclass OvR)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_pr_multiclass(y_true_bin, probs, labels):
    fig = go.Figure()
    for i, label in enumerate(labels):
        if y_true_bin[:, i].sum() == 0:
            continue
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], probs[:, i])
        pr_auc = auc(recall, precision)
        fig.add_trace(
            go.Scatter(
                x=recall,
                y=precision,
                mode="lines",
                name=f"{label} (AUC={pr_auc:.3f})",
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_class_metrics(class_df):
    if class_df.empty:
        return empty_plotly("Class metrics belum tersedia.")
    melted = class_df.melt(
        id_vars=["label"],
        value_vars=["precision", "recall", "f1"],
        var_name="metric",
        value_name="score",
    )
    fig = px.bar(
        melted,
        x="label",
        y="score",
        color="metric",
        barmode="group",
        color_discrete_sequence=["#ff7a18", "#4361ee", "#00a896"],
    )
    fig.update_layout(
        template="plotly_white",
        title="Precision / Recall / F1 per Class",
        xaxis_title="Label",
        yaxis_title="Score",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_confidence_distribution(y_true, y_pred, conf):
    df = pd.DataFrame(
        {
            "confidence": conf,
            "status": np.where(np.array(y_true) == np.array(y_pred), "Correct", "Misclassified"),
        }
    )
    fig = px.histogram(
        df,
        x="confidence",
        color="status",
        nbins=25,
        barmode="overlay",
        opacity=0.65,
        color_discrete_map={"Correct": "#00a896", "Misclassified": "#ef476f"},
    )
    fig.update_layout(
        template="plotly_white",
        title="Confidence Distribution",
        xaxis_title="Predicted Probability (Top-1)",
        yaxis_title="Count",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_training_loss(train_df):
    if train_df.empty:
        return empty_plotly("Training history tidak ditemukan.")
    fig = px.line(train_df, x="epoch", y="loss", markers=True)
    fig.update_traces(line_color="#ff7a18")
    fig.update_layout(
        template="plotly_white",
        title="Training Loss Curve",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_eval_loss(eval_df):
    if eval_df.empty:
        return empty_plotly("Eval history tidak ditemukan.")
    fig = px.line(eval_df, x="epoch", y="eval_loss", markers=True)
    fig.update_traces(line_color="#ef476f")
    fig.update_layout(
        template="plotly_white",
        title="Eval Loss Curve",
        xaxis_title="Epoch",
        yaxis_title="Loss",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_eval_metrics(eval_df):
    if eval_df.empty:
        return empty_plotly("Eval metrics tidak ditemukan.")
    fig = go.Figure()
    if "eval_f1_macro" in eval_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eval_df["epoch"],
                y=eval_df["eval_f1_macro"],
                mode="lines+markers",
                name="Eval F1 Macro",
                line=dict(color="#00a896"),
            )
        )
    if "eval_accuracy" in eval_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eval_df["epoch"],
                y=eval_df["eval_accuracy"],
                mode="lines+markers",
                name="Eval Accuracy",
                line=dict(color="#4361ee"),
            )
        )
    if "eval_f1_weighted" in eval_df.columns:
        fig.add_trace(
            go.Scatter(
                x=eval_df["epoch"],
                y=eval_df["eval_f1_weighted"],
                mode="lines+markers",
                name="Eval F1 Weighted",
                line=dict(color="#ff7a18"),
            )
        )
    fig.update_layout(
        template="plotly_white",
        title="Eval Metrics Curve (Accuracy/F1)",
        xaxis_title="Epoch",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.01]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def plot_learning_rate(train_df):
    if train_df.empty or "learning_rate" not in train_df.columns:
        return empty_plotly("Learning rate history tidak ditemukan.")
    lr_df = train_df[train_df["learning_rate"].notna()].copy()
    if lr_df.empty:
        return empty_plotly("Learning rate history tidak ditemukan.")
    fig = px.line(lr_df, x="epoch", y="learning_rate", markers=True)
    fig.update_traces(line_color="#7c3aed")
    fig.update_layout(
        template="plotly_white",
        title="Learning Rate Schedule",
        xaxis_title="Epoch",
        yaxis_title="Learning Rate",
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def load_model_metrics():
    metrics_path = BASE_DIR.parent / "model_metrics.json"
    if not metrics_path.exists():
        return pd.DataFrame()
    try:
        raw = json.loads(metrics_path.read_text(encoding="utf-8"))
    except Exception:
        return pd.DataFrame()

    rows = []
    for model_id, metrics in raw.items():
        rows.append(
            {
                "model_id": str(model_id),
                "eval_accuracy": metrics.get("eval_accuracy"),
                "eval_f1_macro": metrics.get("eval_f1_macro"),
                "eval_f1_weighted": metrics.get("eval_f1_weighted"),
            }
        )
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    for col in ["eval_accuracy", "eval_f1_macro", "eval_f1_weighted"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["model_short"] = df["model_id"].map(lambda x: x.split("/")[-1] if "/" in x else x)
    return df.sort_values("eval_f1_macro", ascending=False).reset_index(drop=True)


def plot_model_comparison(metrics_df):
    if metrics_df.empty:
        return empty_plotly("Perbandingan 5 model belum ditemukan.")
    melted = metrics_df.melt(
        id_vars=["model_short"],
        value_vars=["eval_accuracy", "eval_f1_macro", "eval_f1_weighted"],
        var_name="metric",
        value_name="score",
    )
    metric_name_map = {
        "eval_accuracy": "Accuracy",
        "eval_f1_macro": "F1 Macro",
        "eval_f1_weighted": "F1 Weighted",
    }
    melted["metric"] = melted["metric"].map(metric_name_map).fillna(melted["metric"])

    fig = px.bar(
        melted,
        x="model_short",
        y="score",
        color="metric",
        barmode="group",
        color_discrete_sequence=["#4361ee", "#00a896", "#ff7a18"],
    )
    fig.update_layout(
        template="plotly_white",
        title="Perbandingan 5 Model Transformer (Training Result)",
        xaxis_title="Model",
        yaxis_title="Score",
        yaxis=dict(range=[0.8, 1.01]),
        margin=dict(l=20, r=20, t=60, b=20),
    )
    return fig


def generate_model_evaluation(uploaded_file, test_size):
    def empty_result(message):
        empty = empty_plotly("Evaluasi gagal.")
        return (
            message,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            empty,
            pd.DataFrame(),
            pd.DataFrame(),
        )

    try:
        df, data_path = load_eval_df(uploaded_file)
    except Exception as exc:
        return empty_result(f"### Error Evaluasi\n`{exc}`")

    if len(df) < 30:
        return empty_result("### Error Evaluasi\nData terlalu sedikit. Minimal 30 baris berlabel.")

    labels = [lbl for lbl in get_model_label_order() if lbl in TARGET_LABELS]
    if not labels:
        labels = TARGET_LABELS

    dup_count = int(df.duplicated(subset=["content", "aspect"]).sum())
    cache_key = (
        str(data_path.resolve()),
        data_path.stat().st_mtime_ns,
        float(test_size),
        len(df),
        dup_count,
        tuple(labels),
    )
    if cache_key in _eval_cache:
        return _eval_cache[cache_key]

    try:
        X_train, X_test, y_train, y_test = train_test_split(
            df["content"],
            df["aspect"],
            test_size=float(test_size),
            random_state=42,
            stratify=df["aspect"],
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            df["content"],
            df["aspect"],
            test_size=float(test_size),
            random_state=42,
            stratify=None,
        )

    probs = predict_probabilities(X_test.tolist(), labels)
    pred_idx = np.argmax(probs, axis=1)
    y_pred = [labels[i] for i in pred_idx]
    conf = probs[np.arange(len(pred_idx)), pred_idx]

    y_test_bin = label_binarize(y_test, classes=labels)
    acc = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    f1_weighted = f1_score(y_test, y_pred, average="weighted")
    precision_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)

    try:
        roc_auc_macro = roc_auc_score(y_test_bin, probs, average="macro", multi_class="ovr")
        roc_auc_weighted = roc_auc_score(y_test_bin, probs, average="weighted", multi_class="ovr")
    except Exception:
        roc_auc_macro = np.nan
        roc_auc_weighted = np.nan

    summary = [
        "### Evaluasi Model",
        f"- Data evaluasi: `{data_path}`",
        f"- Total data berlabel (full, tanpa dedup): **{len(df):,}**",
        f"- Duplikat `content+aspect` yang tetap dipakai: **{dup_count:,}**",
        f"- Split test: **{int(float(test_size) * 100)}%** ({len(X_test):,} sampel), train: **{len(X_train):,}** sampel",
        f"- Accuracy: **{acc:.4f}**",
        f"- F1 Macro: **{f1_macro:.4f}**",
        f"- F1 Weighted: **{f1_weighted:.4f}**",
        f"- Precision Macro: **{precision_macro:.4f}**",
        f"- Recall Macro: **{recall_macro:.4f}**",
        f"- ROC-AUC Macro (OvR): **{roc_auc_macro:.4f}**" if pd.notna(roc_auc_macro) else "- ROC-AUC Macro (OvR): **N/A**",
        f"- ROC-AUC Weighted (OvR): **{roc_auc_weighted:.4f}**" if pd.notna(roc_auc_weighted) else "- ROC-AUC Weighted (OvR): **N/A**",
    ]
    summary_md = "\n".join(summary)

    class_rows = []
    for label in labels:
        label_mask = np.array(y_test) == label
        if label_mask.sum() == 0:
            continue
        pred_label_mask = np.array(y_pred) == label
        p = precision_score(label_mask, pred_label_mask, zero_division=0)
        r = recall_score(label_mask, pred_label_mask, zero_division=0)
        f1 = f1_score(label_mask, pred_label_mask, zero_division=0)
        class_rows.append(
            {
                "label": label,
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f1), 4),
                "support": int(label_mask.sum()),
            }
        )
    class_df = pd.DataFrame(class_rows).sort_values("label").reset_index(drop=True)

    miss_df = pd.DataFrame(
        {
            "content": X_test.tolist(),
            "true_label": y_test.tolist(),
            "pred_label": y_pred,
            "confidence": conf,
        }
    )
    miss_df = miss_df[miss_df["true_label"] != miss_df["pred_label"]].copy()
    if not miss_df.empty:
        miss_df["confidence"] = miss_df["confidence"].round(4)
        miss_df = miss_df.sort_values("confidence", ascending=False).head(80).reset_index(drop=True)

    confusion_count_fig = plot_confusion_matrix(y_test, y_pred, labels, normalize=False)
    confusion_norm_fig = plot_confusion_matrix(y_test, y_pred, labels, normalize=True)
    roc_fig = plot_roc_multiclass(y_test_bin, probs, labels)
    pr_fig = plot_pr_multiclass(y_test_bin, probs, labels)
    class_metric_fig = plot_class_metrics(class_df)
    conf_dist_fig = plot_confidence_distribution(y_test, y_pred, conf)

    train_history_df, eval_history_df = load_training_history()
    train_loss_fig = plot_training_loss(train_history_df)
    eval_loss_fig = plot_eval_loss(eval_history_df)
    eval_metric_fig = plot_eval_metrics(eval_history_df)
    lr_fig = plot_learning_rate(train_history_df)
    model_compare_fig = plot_model_comparison(load_model_metrics())

    result = (
        summary_md,
        confusion_count_fig,
        confusion_norm_fig,
        class_metric_fig,
        conf_dist_fig,
        roc_fig,
        pr_fig,
        train_loss_fig,
        eval_loss_fig,
        eval_metric_fig,
        lr_fig,
        model_compare_fig,
        class_df,
        miss_df,
    )
    _eval_cache[cache_key] = result
    return result


_launch_params = inspect.signature(gr.Blocks.launch).parameters
_launch_accepts_css = "css" in _launch_params
_launch_accepts_theme = "theme" in _launch_params

blocks_kwargs = {"title": "Lemon8 Insight Dashboard"}
if not _launch_accepts_css:
    blocks_kwargs["css"] = CUSTOM_CSS
if not _launch_accepts_theme:
    blocks_kwargs["theme"] = THEME

with gr.Blocks(**blocks_kwargs) as demo:
    with gr.Row(elem_id="hero"):
        if LOGO_PATH:
            gr.Image(
                value=LOGO_PATH,
                show_label=False,
                container=False,
                elem_id="logo-box",
                width=82,
                height=82,
            )
        gr.HTML(
            """
            <div>
              <h1 id="hero-title">Lemon8 Insight Studio</h1>
              <p id="hero-sub">Dashboard analitik yang fokus ke tema bisnis: driver kepuasan, pain points, dan opportunity matrix.</p>
            </div>
            """
        )

    with gr.Tab("Prediksi Model"):
        model_status_md = gr.Markdown(value=model_status_text())
        text_input = gr.Textbox(lines=4, label="Masukkan ulasan")
        with gr.Row():
            predict_btn = gr.Button("Prediksi", variant="primary")
            clear_btn = gr.Button("Clear")
        pred_output = gr.JSON(label="Hasil Prediksi")
        predict_btn.click(
            predict_label,
            inputs=text_input,
            outputs=pred_output,
            queue=False,
            show_progress="hidden",
        )
        text_input.submit(
            predict_label,
            inputs=text_input,
            outputs=pred_output,
            queue=False,
            show_progress="hidden",
        )
        clear_btn.click(
            lambda: ("", None),
            inputs=None,
            outputs=[text_input, pred_output],
            queue=False,
            show_progress="hidden",
        )

    with gr.Tab("Dashboard Analitik"):
        with gr.Row():
            file_input = gr.File(
                label="Upload data (CSV/XLSX) - opsional",
                file_types=[".csv", ".xlsx"],
                type="filepath",
            )
            label_filter = gr.Dropdown(
                choices=["Semua"] + TARGET_LABELS + ["Unknown"],
                value="Semua",
                label="Filter Label",
            )
            top_n_slider = gr.Slider(minimum=6, maximum=30, step=1, value=14, label="Kedalaman Insight Tema")
            refresh_btn = gr.Button("Refresh Insight", variant="primary")

        kpi_html = gr.HTML(value="<div style='padding:10px;color:#475569;'>Klik <b>Refresh Insight</b> untuk generate dashboard.</div>")
        insight_md = gr.Markdown(value="### Insight Bisnis Otomatis\n- Klik `Refresh Insight` untuk memproses data.")

        with gr.Row():
            label_plot = gr.Plot(label="Distribusi Label")
            timeline_plot = gr.Plot(label="Tren Percakapan")

        with gr.Row():
            theme_plot = gr.Plot(label="Tema Dominan")
            opp_plot = gr.Plot(label="Opportunity Matrix")

        with gr.Row():
            driver_plot = gr.Plot(label="Delight Drivers")
            pain_plot = gr.Plot(label="Pain Points")

        wordcloud_plot = gr.Plot(label="Wordcloud Insightful")

        outputs = [
            kpi_html,
            insight_md,
            label_plot,
            theme_plot,
            driver_plot,
            pain_plot,
            opp_plot,
            timeline_plot,
            wordcloud_plot,
        ]

        refresh_btn.click(
            generate_dashboard,
            inputs=[file_input, label_filter, top_n_slider],
            outputs=outputs,
        )

    with gr.Tab("Evaluasi Model"):
        with gr.Row():
            eval_file_input = gr.File(
                label="Data evaluasi (CSV/XLSX) - opsional",
                file_types=[".csv", ".xlsx"],
                type="filepath",
            )
            eval_split_slider = gr.Slider(
                minimum=0.1,
                maximum=0.4,
                step=0.05,
                value=0.2,
                label="Test Split",
            )
            eval_btn = gr.Button("Generate Evaluasi", variant="primary")

        eval_summary_md = gr.Markdown(value="### Evaluasi Model\n- Klik `Generate Evaluasi` untuk menampilkan evaluasi full all-in.")

        with gr.Row():
            confusion_count_plot = gr.Plot(label="Confusion Matrix (Count)")
            confusion_norm_plot = gr.Plot(label="Confusion Matrix (Normalized)")

        with gr.Row():
            class_metric_plot = gr.Plot(label="Class Metrics")
            confidence_plot = gr.Plot(label="Confidence Distribution")

        with gr.Row():
            roc_plot = gr.Plot(label="ROC-AUC Curve")
            pr_plot = gr.Plot(label="Precision-Recall Curve")

        with gr.Row():
            train_loss_plot = gr.Plot(label="Training Loss")
            eval_loss_plot = gr.Plot(label="Eval Loss")

        with gr.Row():
            eval_metric_plot = gr.Plot(label="Eval Metrics (Accuracy/F1)")
            learning_rate_plot = gr.Plot(label="Learning Rate Schedule")

        model_compare_plot = gr.Plot(label="Perbandingan 5 Model")
        class_table = gr.Dataframe(
            label="Metrics Per Class",
            headers=["label", "precision", "recall", "f1", "support"],
            datatype=["str", "number", "number", "number", "number"],
            row_count=(3, "dynamic"),
            column_count=(5, "fixed"),
        )
        error_table = gr.Dataframe(
            label="Top Misclassified Samples",
            headers=["content", "true_label", "pred_label", "confidence"],
            datatype=["str", "str", "str", "number"],
            row_count=(12, "dynamic"),
        )

        eval_outputs = [
            eval_summary_md,
            confusion_count_plot,
            confusion_norm_plot,
            class_metric_plot,
            confidence_plot,
            roc_plot,
            pr_plot,
            train_loss_plot,
            eval_loss_plot,
            eval_metric_plot,
            learning_rate_plot,
            model_compare_plot,
            class_table,
            error_table,
        ]
        eval_btn.click(
            generate_model_evaluation,
            inputs=[eval_file_input, eval_split_slider],
            outputs=eval_outputs,
        )

    demo.load(model_status_text, inputs=None, outputs=model_status_md)

if __name__ == "__main__":
    print(preload_classifier())
    launch_kwargs = {
        "server_name": "0.0.0.0",
        "server_port": int(os.getenv("PORT", "7860")),
    }
    if _launch_accepts_css:
        launch_kwargs["css"] = CUSTOM_CSS
    if _launch_accepts_theme:
        launch_kwargs["theme"] = THEME
    demo.launch(**launch_kwargs)
