import os
import sys
import html
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from phobert_predictor import (
    PhoBERTSentimentPredictor,
    resolve_model_dir,
    preprocess_for_phobert,
    HAS_PYVI,
)
from video_sentiment_scorer import VideoSentimentScorer
from transcript_summarizer import (
    extract_video_id,
    process_video_summary,
    format_transcript_with_timestamps,
    summarize_with_gemini,
)
from rag_chatbot import VideoRAGChatbot
from strategy_engine import ContentStrategyEngine
from llm_client import resolve_api_credentials

# ==============================================================================
# CẤU HÌNH TRANG STREAMLIT — TUBEINSIGHT AI DESIGN SYSTEM
# ==============================================================================
st.set_page_config(
    page_title="TubeInsight AI | PhoBERT V3 + RAG + Model 4 V2",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# TUBEINSIGHT AI CSS (Sky-Blue Pastel #f0f7ff + Rounded-3xl Cards + Cyan Gradient)
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #f0f7ff;
    }

    .block-container {
        padding-top: 1.25rem !important;
        padding-bottom: 3rem !important;
        max-width: 1400px;
    }

    /* Sidebar trắng sạch viền sky-100 */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e0f2fe;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.1rem !important;
    }

    /* Top Brand & Pipeline Header Card */
    .ti-header {
        background: rgba(255, 255, 255, 0.92);
        backdrop-filter: blur(12px);
        border: 1px solid #e0f2fe;
        border-radius: 24px;
        padding: 1.15rem 1.5rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 20px -6px rgba(14, 165, 233, 0.12);
    }
    .ti-header-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .ti-brand {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .ti-logo {
        width: 44px; height: 44px;
        border-radius: 16px;
        background: linear-gradient(135deg, #38bdf8 0%, #06b6d4 100%);
        color: #ffffff;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.35rem;
        box-shadow: 0 6px 14px -4px rgba(14, 165, 233, 0.45);
    }
    .ti-title {
        margin: 0;
        font-size: 1.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #0369a1, #0891b2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
    }
    .ti-badge {
        display: inline-block;
        margin-left: 0.5rem;
        padding: 0.18rem 0.62rem;
        font-size: 0.72rem;
        font-weight: 700;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
        border-radius: 999px;
        vertical-align: middle;
    }
    .ti-sub {
        margin: 0.15rem 0 0 0;
        font-size: 0.82rem;
        color: #64748b;
    }
    .ti-pipeline {
        margin-top: 0.9rem;
        padding-top: 0.8rem;
        border-top: 1px solid #e0f2fe;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .ti-steps {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
    }
    .pipe-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.3rem 0.72rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .pipe-done {
        background: #e0f2fe;
        color: #075985;
        border: 1px solid #bae6fd;
    }
    .pipe-idle {
        background: #f1f5f9;
        color: #64748b;
        border: 1px solid #e2e8f0;
    }
    .pipe-arrow { color: #7dd3fc; font-weight: 700; }
    .ti-stat-pill {
        background: #ecfdf5;
        color: #047857;
        border: 1px solid #a7f3d0;
        padding: 0.26rem 0.7rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
    }

    /* Rounded-3xl White Cards */
    .ti-card {
        background: #ffffff;
        border: 1px solid #e0f2fe;
        border-radius: 24px;
        padding: 1.25rem 1.35rem;
        box-shadow: 0 2px 10px rgba(14, 165, 233, 0.05);
        margin-bottom: 1rem;
    }
    .ti-card-sky {
        background: linear-gradient(135deg, #e0f2fe 0%, #ecfeff 100%);
        border: 1px solid #bae6fd;
        border-radius: 24px;
        padding: 1.15rem 1.25rem;
        margin-bottom: 1rem;
    }
    .ti-mini-grid {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.65rem;
        margin-top: 0.7rem;
    }
    .ti-mini-box {
        background: rgba(255, 255, 255, 0.88);
        border: 1px solid #e0f2fe;
        border-radius: 16px;
        padding: 0.7rem 0.85rem;
    }
    .ti-mini-label { font-size: 0.72rem; color: #64748b; font-weight: 600; }
    .ti-mini-val { font-size: 1.15rem; font-weight: 800; color: #0369a1; margin-top: 0.15rem; }

    /* Verdict Banner */
    .verdict-box {
        padding: 1rem 1.25rem;
        border-radius: 20px;
        border: 1.5px solid;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.8rem;
        margin-bottom: 1rem;
    }
    .verdict-pos { background: linear-gradient(135deg, #e0f2fe 0%, #f0f9ff 100%); border-color: #38bdf8; color: #075985; }
    .verdict-neg { background: linear-gradient(135deg, #fff1f2 0%, #ffe4e6 100%); border-color: #fb7185; color: #9f1239; }
    .verdict-mix { background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%); border-color: #fbbf24; color: #92400e; }
    .verdict-title { font-size: 1.12rem; font-weight: 800; margin: 0; }
    .verdict-sub { font-size: 0.82rem; opacity: 0.9; margin-top: 0.15rem; }
    .verdict-score {
        font-size: 1.35rem;
        font-weight: 800;
        padding: 0.35rem 0.85rem;
        border-radius: 14px;
        background: rgba(255,255,255,0.8);
    }

    /* WordCloud Pills */
    .wc-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.55rem;
        padding: 1rem;
        background: #f0f9ff;
        border: 1px solid #e0f2fe;
        border-radius: 18px;
    }
    .wc-pill {
        border-radius: 999px;
        font-weight: 700;
        border: 1px solid;
        display: inline-block;
    }
    .wc-pos { background: #ffffff; color: #0369a1; border-color: #bae6fd; }
    .wc-neg { background: #fff1f2; color: #be123c; border-color: #fecdd3; }
    .wc-lg { font-size: 0.95rem; padding: 0.42rem 0.95rem; }
    .wc-md { font-size: 0.84rem; padding: 0.34rem 0.82rem; }
    .wc-sm { font-size: 0.76rem; padding: 0.26rem 0.7rem; }

    /* Processed Comment Card (Raw + NLP Normalized) */
    .cmt-card {
        padding: 0.9rem 1.05rem;
        border-radius: 18px;
        background: #f8fbff;
        border: 1px solid #e0f2fe;
        margin-bottom: 0.7rem;
    }
    .cmt-top {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.4rem;
    }
    .s-badge {
        display: inline-block;
        padding: 0.16rem 0.58rem;
        border-radius: 999px;
        font-size: 0.7rem;
        font-weight: 700;
        border: 1px solid;
    }
    .s-pos { background: #e0f2fe; color: #0369a1; border-color: #bae6fd; }
    .s-neg { background: #ffe4e6; color: #be123c; border-color: #fecdd3; }
    .s-neu { background: #f1f5f9; color: #475569; border-color: #cbd5e1; }
    .cmt-raw { font-size: 0.9rem; color: #1e293b; line-height: 1.5; margin: 0; }
    .cmt-norm {
        margin-top: 0.45rem;
        padding: 0.38rem 0.65rem;
        background: #ffffff;
        border: 1px solid #e0f2fe;
        border-radius: 10px;
        font-size: 0.77rem;
        color: #475569;
    }
    .cmt-norm b { color: #0284c7; }

    /* Praise & Complaint Dual Cards (Tab 2) */
    .praise-box {
        background: linear-gradient(180deg, #ecfdf5 0%, #ffffff 55%);
        border: 1px solid #a7f3d0;
        border-radius: 24px;
        padding: 1.2rem 1.3rem;
        height: 100%;
    }
    .complaint-box {
        background: linear-gradient(180deg, #fff1f2 0%, #ffffff 55%);
        border: 1px solid #fecdd3;
        border-radius: 24px;
        padding: 1.2rem 1.3rem;
        height: 100%;
    }
    .inner-quote {
        background: #ffffff;
        border-radius: 16px;
        padding: 0.8rem 0.95rem;
        margin-bottom: 0.65rem;
        font-size: 0.85rem;
        line-height: 1.5;
        color: #334155;
    }
    .inner-quote-pos { border: 1px solid #d1fae5; }
    .inner-quote-neg { border: 1px solid #ffe4e6; }

    /* Strategy Action Cards (Model 4 V2) */
    .strat-card {
        background: #ffffff;
        border: 1px solid #e0f2fe;
        border-radius: 20px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 6px rgba(14, 165, 233, 0.04);
    }
    .strat-rec {
        border: 1.5px solid #0ea5e9;
        background: linear-gradient(180deg, #f0f9ff 0%, #ffffff 50%);
    }
    .strat-head {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .strat-name { font-weight: 700; font-size: 0.92rem; color: #0f172a; }
    .b-rec {
        background: linear-gradient(90deg, #0ea5e9, #06b6d4);
        color: #ffffff;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .b-low {
        background: #f1f5f9;
        color: #64748b;
        font-size: 0.7rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .bar-track {
        width: 100%; height: 8px;
        background: #e0f2fe;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.4rem 0;
    }
    .bar-rec { height: 100%; background: linear-gradient(90deg, #0ea5e9, #06b6d4); border-radius: 999px; }
    .bar-low { height: 100%; background: #94a3b8; border-radius: 999px; }
    .strat-nums { font-size: 0.78rem; color: #475569; display: flex; justify-content: space-between; }

    /* Streamlit Tabs styled like TubeInsight AI */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #ffffff;
        padding: 0.4rem;
        border-radius: 18px;
        border: 1px solid #e0f2fe;
        box-shadow: 0 2px 8px rgba(14, 165, 233, 0.05);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 13px !important;
        padding: 0.55rem 1rem !important;
        font-weight: 600 !important;
        font-size: 0.85rem !important;
        color: #475569 !important;
        background: transparent !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(90deg, #0ea5e9, #06b6d4) !important;
        color: #ffffff !important;
        box-shadow: 0 3px 10px -2px rgba(14, 165, 233, 0.4) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }

    /* RAG Chat Header */
    .rag-head {
        background: linear-gradient(90deg, #f0f9ff 0%, #ecfeff 100%);
        border: 1px solid #bae6fd;
        border-radius: 18px;
        padding: 0.85rem 1.15rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.85rem;
    }
    .rag-meta-tag {
        display: inline-block;
        background: #e0f2fe;
        color: #0369a1;
        border: 1px solid #bae6fd;
        border-radius: 8px;
        padding: 0.16rem 0.55rem;
        font-size: 0.72rem;
        font-family: monospace;
        margin-bottom: 0.4rem;
    }

    /* Timeline Summary box */
    .timeline-box {
        border-left: 3px solid #7dd3fc;
        padding-left: 1.1rem;
        margin-left: 0.4rem;
        line-height: 1.65;
    }

    /* Meta Chips */
    .chip-row { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.65rem; }
    .meta-chip {
        background: #f0f9ff;
        color: #0369a1;
        border: 1px solid #bae6fd;
        font-size: 0.76rem;
        font-weight: 600;
        padding: 0.24rem 0.65rem;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CACHE TẢI MODEL PHOBERT V3 (TỰ TẢI TỪ HUGGING FACE), MODEL 4 V2 & DATA
# ==============================================================================
@st.cache_resource(show_spinner="⏳ Đang nạp mô hình PhoBERT V3 (lần đầu sẽ tự tải từ Hugging Face ~540MB)...")
def load_phobert_model():
    model_dir = resolve_model_dir(BASE_DIR)
    if not model_dir:
        try:
            from huggingface_hub import snapshot_download
            hf_target = os.path.join(BASE_DIR, "model", "phobert_youtube_sentiment_v3")
            os.makedirs(hf_target, exist_ok=True)
            snapshot_download(
                repo_id="nhanne/youtube-nlp-phobert-app",
                repo_type="model",
                local_dir=hf_target,
                allow_patterns=[
                    "**/*.safetensors",
                    "**/config.json",
                    "**/inference_config.json",
                    "**/vocab.txt",
                    "**/bpe.codes",
                    "**/tokenizer*",
                    "**/added_tokens.json",
                    "**/special_tokens_map.json",
                ],
            )
            model_dir = resolve_model_dir(BASE_DIR)
        except Exception as e:
            st.warning(f"⚠️ Không thể tự tải PhoBERT V3 từ Hugging Face: {e}")
            return None, None
    if not model_dir:
        return None, None
    return PhoBERTSentimentPredictor(model_dir), model_dir


@st.cache_resource(show_spinner=False)
def load_strategy_engine():
    return ContentStrategyEngine(top_n_keywords=8)


@st.cache_data(show_spinner="⏳ Đang nạp kho dữ liệu Demo...")
def load_demo_datasets():
    data_dir = os.path.join(BASE_DIR, "data")
    v_path = os.path.join(data_dir, "videos_clean.csv")
    c_path = os.path.join(data_dir, "comments_clean.csv")
    t_path = os.path.join(data_dir, "transcripts_clean.csv")

    df_v = pd.read_csv(v_path) if os.path.isfile(v_path) else pd.DataFrame()
    df_c = pd.read_csv(c_path) if os.path.isfile(c_path) else pd.DataFrame()
    df_t = pd.read_csv(t_path) if os.path.isfile(t_path) else pd.DataFrame()

    if not df_c.empty and "text_normalized" not in df_c.columns:
        df_c["text_normalized"] = df_c["text_clean"].fillna(df_c.get("text_original", "")).astype(str)
    return df_v, df_c, df_t


def fetch_live_comments(video_url: str, max_comments: int = 100) -> pd.DataFrame:
    try:
        from youtube_comment_downloader import YoutubeCommentDownloader, SORT_BY_POPULAR
        downloader = YoutubeCommentDownloader()
        vid = extract_video_id(video_url)
        gen = downloader.get_comments_from_url(f"https://www.youtube.com/watch?v={vid}", sort_by=SORT_BY_POPULAR)
        rows = []
        for idx, c in enumerate(gen):
            if idx >= max_comments:
                break
            votes_raw = str(c.get("votes", "0")).strip().upper().replace(",", "")
            likes = 0
            try:
                if "K" in votes_raw:
                    likes = int(float(votes_raw.replace("K", "")) * 1000)
                elif "M" in votes_raw:
                    likes = int(float(votes_raw.replace("M", "")) * 1000000)
                else:
                    likes = int(float(votes_raw)) if votes_raw else 0
            except ValueError:
                likes = 0
            rows.append({
                "author": c.get("author", "Ẩn danh"),
                "text_normalized": c.get("text", "").strip(),
                "like_count": likes,
            })
        return pd.DataFrame(rows)
    except ImportError:
        st.warning("⚠️ Cần cài `pip install youtube-comment-downloader` để cào comment từ link mới.")
        return pd.DataFrame()
    except Exception as e:
        st.error(f"❌ Không thể cào comment từ link này: {e}")
        return pd.DataFrame()


# ==============================================================================
# KHỞI TẠO & SIDEBAR
# ==============================================================================
predictor, model_dir = load_phobert_model()
strategy_engine = load_strategy_engine()
df_videos, df_comments, df_transcripts = load_demo_datasets()
offline_transcript_vids = set(df_transcripts["video_id"].unique()) if not df_transcripts.empty else set()
env_prov, env_key, env_model = resolve_api_credentials()

m4_ver = (strategy_engine.bundle or {}).get("version", "v2").upper()
m4_name = (strategy_engine.bundle or {}).get("model_name", "linsvm_cal")

with st.sidebar:
    st.markdown("### ✨ TubeInsight AI")
    st.caption("Chọn video từ kho Demo hoặc dán Link YouTube bất kỳ")

    mode = st.radio(
        "Nguồn dữ liệu:",
        ["📂 Kho Video Demo", "🔗 Link YouTube Live"],
        index=0,
        horizontal=True,
    )

    selected_video_info = None
    live_url = ""
    max_live_comments = 80

    if mode == "📂 Kho Video Demo" and not df_videos.empty:
        only_with_sub = st.toggle(f"Chỉ hiện {len(offline_transcript_vids)} video có phụ đề offline", value=True)
        vid_counts = df_comments["video_id"].value_counts()
        avail = df_videos[df_videos["video_id"].isin(vid_counts[vid_counts >= 5].index)].copy()
        avail["n_cmt"] = avail["video_id"].map(vid_counts)
        avail["has_sub"] = avail["video_id"].isin(offline_transcript_vids)

        if only_with_sub:
            avail = avail[avail["has_sub"]]

        topics = ["Tất cả chủ đề"] + sorted(avail["topic"].dropna().unique().tolist())
        sel_topic = st.selectbox("Chủ đề:", topics)
        if sel_topic != "Tất cả chủ đề":
            avail = avail[avail["topic"] == sel_topic]

        search_kw = st.text_input("Tìm tiêu đề video:", placeholder="Nhập từ khóa...")
        if search_kw.strip():
            avail = avail[avail["title"].str.contains(search_kw.strip(), case=False, na=False)]

        avail = avail.sort_values(by=["has_sub", "n_cmt"], ascending=[False, False]).head(100)
        if not avail.empty:
            options = {
                f"{'🎬 ' if r['has_sub'] else ''}[{r['topic']}] {str(r['title'])[:50]} ({int(r['n_cmt'])} cmt)": r["video_id"]
                for _, r in avail.iterrows()
            }
            sel_label = st.selectbox("Chọn Video:", list(options.keys()))
            sel_vid = options[sel_label]
            selected_video_info = avail[avail["video_id"] == sel_vid].iloc[0].to_dict()
        else:
            st.warning("Không tìm thấy video phù hợp.")
    else:
        live_url = st.text_input("Dán Link YouTube:", placeholder="https://www.youtube.com/watch?v=...")
        max_live_comments = st.slider("Số bình luận tối đa:", 20, 300, 80, 20)

    run_btn = st.button("🔍 Phân tích AI ngay", type="primary", use_container_width=True)

    st.divider()

    with st.expander("⚙️ Tham số & API Key", expanded=False):
        tau = st.slider("Ngưỡng phán đoán Video (τ)", 0.05, 0.40, 0.15, 0.05)
        if env_key:
            st.caption(f"🟢 API từ `.env`: `{env_prov.upper()} • {env_model}`")
        gemini_key = st.text_input(
            "Ghi đè API Key (tùy chọn):",
            value="",
            type="password",
            help="Hỗ trợ Gemini, Groq (miễn phí), OpenAI.",
        )

    with st.expander("🖥️ Trạng thái Pipeline", expanded=True):
        if predictor:
            st.markdown(f"✅ **PhoBERT V3** (`{str(predictor.device).upper()}` · `neg_alpha={predictor.neg_alpha}`)")
        else:
            st.error("❌ Chưa nạp được PhoBERT V3")
        if strategy_engine.bundle:
            st.markdown(f"✅ **Model 4 {m4_ver}** (`{m4_name}` · 4 nhãn)")
        else:
            st.warning("⚠️ Chưa nạp được Model 4")


# ==============================================================================
# CHẠY PIPELINE KHI BẤM NÚT
# ==============================================================================
if run_btn:
    if not predictor:
        st.error("❌ Chưa tìm thấy model PhoBERT trong thư mục `Demo/model/`!")
    else:
        target_vid = None
        video_meta = {}
        target_comments_df = pd.DataFrame()

        if mode.startswith("📂") and selected_video_info:
            target_vid = selected_video_info["video_id"]
            video_meta = selected_video_info
            target_comments_df = df_comments[df_comments["video_id"] == target_vid].copy()
        elif live_url.strip():
            target_vid = extract_video_id(live_url)
            video_meta = {
                "video_id": target_vid,
                "title": f"Video YouTube ({target_vid})",
                "channel_title": "YouTube Live",
                "topic": "Live URL",
                "video_url": f"https://www.youtube.com/watch?v={target_vid}",
            }
            local_c = df_comments[df_comments["video_id"] == target_vid]
            if len(local_c) > 0:
                target_comments_df = local_c.copy()
                local_v = df_videos[df_videos["video_id"] == target_vid]
                if len(local_v) > 0:
                    video_meta = local_v.iloc[0].to_dict()
            else:
                with st.spinner("⏳ Đang cào bình luận trực tiếp từ YouTube..."):
                    target_comments_df = fetch_live_comments(live_url, max_comments=max_live_comments)

        if target_vid and not target_comments_df.empty:
            progress = st.progress(0, text="🤖 Bước 2/4: PhoBERT V3 đang phân tích cảm xúc bình luận...")
            texts = target_comments_df["text_normalized"].fillna("").astype(str).tolist()
            preds = predictor.predict_batch(
                texts,
                batch_size=32,
                progress_callback=lambda p: progress.progress(p, text=f"🤖 PhoBERT V3 đang phân tích... {int(p*100)}%"),
            )
            progress.empty()

            target_comments_df["sentiment"] = [p["sentiment"] for p in preds]
            target_comments_df["sentiment_label"] = [p["label"] for p in preds]
            target_comments_df["confidence"] = [p["confidence"] for p in preds]

            score_res = VideoSentimentScorer(tau=tau).calculate_score(target_comments_df)

            with st.spinner("📝 Bước 3/4: Đang xử lý phụ đề & tóm tắt nội dung video..."):
                if target_vid in offline_transcript_vids:
                    sub_df = df_transcripts[df_transcripts["video_id"] == target_vid].sort_values("seg_idx")
                    tr_list = [{"start": r["start"], "text": r["text"]} for _, r in sub_df.iterrows()]
                    formatted_tr = format_transcript_with_timestamps(tr_list)
                    sum_text = summarize_with_gemini(formatted_tr, api_key=gemini_key)
                    summary_res = {
                        "video_id": target_vid,
                        "has_transcript": True,
                        "transcript_lines_count": len(tr_list),
                        "formatted_transcript": formatted_tr,
                        "summary": sum_text,
                        "source": "offline_dataset",
                    }
                else:
                    summary_res = process_video_summary(
                        target_vid,
                        api_key=gemini_key,
                        fallback_title=str(video_meta.get("title", "")),
                        fallback_desc=str(video_meta.get("description", "")),
                        fallback_comments=texts[:10],
                    )

            with st.spinner("🎯 Bước 4/4: Model 4 V2 đang phân tích chiến lược nội dung..."):
                content_for_m4 = summary_res.get("formatted_transcript") or (
                    str(video_meta.get("title", "")) + ". " + str(video_meta.get("description", ""))[:1500]
                )
                strategy_res = strategy_engine.generate_recommendations(
                    target_comments_df,
                    video_summary=summary_res.get("summary", ""),
                    api_key=gemini_key,
                    content_text=content_for_m4,
                    score_res=score_res,
                )

            st.session_state["analysis"] = {
                "video_id": target_vid,
                "video_meta": video_meta,
                "comments_df": target_comments_df,
                "score_res": score_res,
                "summary_res": summary_res,
                "strategy_res": strategy_res,
            }
            st.session_state["chat_history"] = []
        else:
            st.warning("⚠️ Không có bình luận nào để phân tích.")


# ==============================================================================
# HEADER TUBEINSIGHT AI + THANH TRẠNG THÁI PIPELINE 4 BƯỚC
# ==============================================================================
analysis = st.session_state.get("analysis")
p_cls = "pipe-done" if analysis else "pipe-idle"
cmt_stat = f"✅ {analysis['score_res']['total_comments']:,} bình luận sạch đã phân tích" if analysis else "⚡ Sẵn sàng phân tích"

st.markdown(f"""
<div class="ti-header">
    <div class="ti-header-top">
        <div class="ti-brand">
            <div class="ti-logo">✨</div>
            <div>
                <div>
                    <span class="ti-title">TubeInsight AI</span>
                    <span class="ti-badge">RAG + PhoBERT V3 + Model 4 {m4_ver}</span>
                </div>
                <p class="ti-sub">Phân tích đa chiều nội dung, cảm xúc cộng đồng & chiến lược sáng tạo YouTube</p>
            </div>
        </div>
        <span class="ti-stat-pill">{cmt_stat}</span>
    </div>
    <div class="ti-pipeline">
        <div class="ti-steps">
            <span class="pipe-pill {p_cls}">🗄️ 1. Data & NLP Preprocessing</span>
            <span class="pipe-arrow">→</span>
            <span class="pipe-pill {p_cls}">🤖 2. PhoBERT V3 Sentiment</span>
            <span class="pipe-arrow">→</span>
            <span class="pipe-pill {p_cls}">🎯 3. Model 4 {m4_ver} ({m4_name})</span>
            <span class="pipe-arrow">→</span>
            <span class="pipe-pill {p_cls}">✨ 4. Dual-Retrieval RAG Ready</span>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# NỘI DUNG CHÍNH — LAYOUT 2 CỘT (4/12 TRÁI: VIDEO & CHỈ SỐ | 8/12 PHẢI: TABS)
# ==============================================================================
if analysis:
    meta = analysis["video_meta"]
    c_df = analysis["comments_df"]
    score = analysis["score_res"]
    summary = analysis["summary_res"]
    strategy = analysis["strategy_res"]
    dist = score["distribution"]
    avg_conf = float(c_df["confidence"].mean() * 100) if "confidence" in c_df.columns else 0.0

    col_left, col_right = st.columns([4.2, 7.8], gap="large")

    # ------------------------------------------------------------------
    # CỘT TRÁI (4/12): VIDEO PLAYER + METADATA + CHỈ SỐ NLP PIPELINE
    # ------------------------------------------------------------------
    with col_left:
        vid_url = meta.get("video_url") or f"https://www.youtube.com/watch?v={analysis['video_id']}"
        st.video(vid_url)

        has_tr_chip = "📝 Có phụ đề" if summary.get("has_transcript") else "📄 Tóm tắt dự phòng"
        st.markdown(f"""
        <div class="ti-card" style="margin-top:0.75rem;">
            <div style="font-weight:800; font-size:0.98rem; color:#0f172a; line-height:1.4;">
                {html.escape(str(meta.get('title', 'Video YouTube')))}
            </div>
            <div class="chip-row">
                <span class="meta-chip">📺 {html.escape(str(meta.get('channel_title', 'N/A'))[:26])}</span>
                <span class="meta-chip">🏷️ {html.escape(str(meta.get('topic', 'N/A')))}</span>
                <span class="meta-chip">{has_tr_chip}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        box_cls = "verdict-pos" if score["color"] == "green" else ("verdict-neg" if score["color"] == "red" else "verdict-mix")
        st.markdown(f"""
        <div class="verdict-box {box_cls}">
            <div>
                <div class="verdict-title">{score['icon']} {score['verdict']}</div>
                <div class="verdict-sub">Ngưỡng τ = ±{tau} · Có trọng số lượt like</div>
            </div>
            <div class="verdict-score">{score['s_video']:+.3f}</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="ti-card-sky">
            <div style="font-size:0.74rem; font-weight:800; text-transform:uppercase; letter-spacing:0.05em; color:#075985;">
                ⚙️ Chỉ số NLP & RAG Pipeline
            </div>
            <div class="ti-mini-grid">
                <div class="ti-mini-box">
                    <div class="ti-mini-label">Độ tin cậy PhoBERT V3</div>
                    <div class="ti-mini-val">{avg_conf:.1f}%</div>
                </div>
                <div class="ti-mini-box">
                    <div class="ti-mini-label">Bình luận đã xử lý</div>
                    <div class="ti-mini-val" style="color:#0891b2;">{score['total_comments']:,}</div>
                </div>
                <div class="ti-mini-box">
                    <div class="ti-mini-label">Tích cực / Tiêu cực</div>
                    <div class="ti-mini-val" style="font-size:0.98rem;">{dist['positive_pct']}% / {dist['negative_pct']}%</div>
                </div>
                <div class="ti-mini-box">
                    <div class="ti-mini-label">Tổng lượt thích</div>
                    <div class="ti-mini-val" style="color:#0284c7;">{score.get('total_likes', 0):,}</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # CỘT PHẢI (8/12): 5 TABS CHỨC NĂNG
    # ------------------------------------------------------------------
    with col_right:
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 1. Dashboard",
            "📝 2. Tóm tắt & Cộng đồng",
            "🎯 3. Chiến lược (Model 4)",
            "💬 4. Trợ lý AI (RAG)",
            "🧪 5. Test PhoBERT",
        ])

        # --- TAB 1: DASHBOARD PHÂN TÍCH CẢM XÚC, WORDCLOUD & TIỀN XỬ LÝ ---
        with tab1:
            g1, g2 = st.columns([5.2, 6.8], gap="medium")
            with g1:
                st.markdown("**Tỷ lệ Cảm xúc Cộng đồng**  \n<span style='font-size:0.78rem;color:#64748b;'>Phân loại bởi PhoBERT V3 (2-Stage Fine-tuning)</span>", unsafe_allow_html=True)
                fig_pie = go.Figure(data=[go.Pie(
                    labels=["Tích cực", "Tiêu cực", "Trung tính"],
                    values=[dist["positive_count"], dist["negative_count"], dist["neutral_count"]],
                    hole=0.60,
                    marker=dict(colors=["#38bdf8", "#fb7185", "#94a3b8"], line=dict(color="#ffffff", width=2.5)),
                    textinfo="percent",
                    hovertemplate="<b>%{label}</b><br>%{value:,} bình luận (%{percent})<extra></extra>",
                )])
                fig_pie.update_layout(
                    height=240,
                    margin=dict(t=10, b=24, l=5, r=5),
                    paper_bgcolor="rgba(0,0,0,0)",
                    legend=dict(orientation="h", y=-0.15, x=0.5, xanchor="center"),
                    annotations=[dict(text=f"<b>{dist['positive_pct']}%</b><br><span style='font-size:10px;color:#64748b'>Tích cực</span>", x=0.5, y=0.5, font_size=16, showarrow=False)],
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with g2:
                st.markdown("**Phân bố Số lượng & Sức nặng Lượt thích**  \n<span style='font-size:0.78rem;color:#64748b;'>So sánh số bình luận giữa 3 nhóm cảm xúc</span>", unsafe_allow_html=True)
                bar_df = pd.DataFrame({
                    "Cảm xúc": ["Tích cực", "Tiêu cực", "Trung tính"],
                    "Số bình luận": [dist["positive_count"], dist["negative_count"], dist["neutral_count"]],
                })
                fig_bar = px.bar(
                    bar_df, x="Cảm xúc", y="Số bình luận", text="Số bình luận", color="Cảm xúc",
                    color_discrete_map={"Tích cực": "#38bdf8", "Tiêu cực": "#fb7185", "Trung tính": "#94a3b8"},
                )
                fig_bar.update_layout(
                    height=240, showlegend=False, margin=dict(t=15, b=10, l=10, r=10),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                    xaxis_title="", yaxis_title="Số lượng",
                )
                fig_bar.update_traces(textposition="outside", marker_line_width=0)
                st.plotly_chart(fig_bar, use_container_width=True)

            # WordCloud Cụm từ khóa nổi bật (NLP Pills)
            praised_kw = strategy.get("top_praised_aspects", [])
            criticized_kw = strategy.get("top_criticized_aspects", [])
            if praised_kw or criticized_kw:
                st.markdown("**# Cụm Từ Khóa Nổi Bật (WordCloud NLP — TF-IDF N-grams)**")
                pills_html = []
                for idx, kw in enumerate(praised_kw[:6]):
                    sz = "wc-lg" if idx < 2 else ("wc-md" if idx < 4 else "wc-sm")
                    pills_html.append(f'<span class="wc-pill wc-pos {sz}">#{html.escape(kw["phrase"])}</span>')
                for idx, kw in enumerate(criticized_kw[:6]):
                    sz = "wc-lg" if idx < 2 else ("wc-md" if idx < 4 else "wc-sm")
                    pills_html.append(f'<span class="wc-pill wc-neg {sz}">#{html.escape(kw["phrase"])}</span>')
                st.markdown(f'<div class="wc-wrap">{"".join(pills_html)}</div>', unsafe_allow_html=True)

            st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

            # Bình luận sau tiền xử lý & gán nhãn PhoBERT (Raw + NLP Normalized)
            st.markdown("**Dữ liệu Bình luận Sau Tiền xử lý & Gán nhãn PhoBERT V3**")
            flt_sent = st.radio(
                "Lọc nhãn:",
                ["Tất cả", "Tích cực", "Tiêu cực", "Trung tính"],
                horizontal=True,
                label_visibility="collapsed",
            )
            sub_c = c_df if flt_sent == "Tất cả" else c_df[c_df["sentiment_label"] == flt_sent]
            sub_c = sub_c.sort_values(by=["like_count", "confidence"], ascending=[False, False])

            for _, r in sub_c.head(6).iterrows():
                lbl = r["sentiment_label"]
                conf = float(r["confidence"])
                raw_txt = str(r["text_normalized"])
                norm_txt = preprocess_for_phobert(raw_txt) or raw_txt
                s_cls = "s-pos" if lbl == "Tích cực" else ("s-neg" if lbl == "Tiêu cực" else "s-neu")
                s_en = "POSITIVE" if lbl == "Tích cực" else ("NEGATIVE" if lbl == "Tiêu cực" else "NEUTRAL")
                author = str(r.get("author", "Khán giả")) if pd.notna(r.get("author", None)) else "Khán giả"
                likes = int(r.get("like_count", 0)) if pd.notna(r.get("like_count", 0)) else 0
                st.markdown(f"""
                <div class="cmt-card">
                    <div class="cmt-top">
                        <div>
                            <span style="font-weight:700;font-size:0.78rem;color:#334155;margin-right:0.45rem;">{html.escape(author)}</span>
                            <span class="s-badge {s_cls}">{s_en} ({conf:.2f})</span>
                        </div>
                        <span style="font-size:0.76rem;color:#0284c7;font-weight:600;">👍 {likes:,} likes</span>
                    </div>
                    <p class="cmt-raw">{html.escape(raw_txt)}</p>
                    <div class="cmt-norm"><b>NLP Normalized:</b> {html.escape(norm_txt)}</div>
                </div>
                """, unsafe_allow_html=True)

            with st.expander(f"📋 Xem toàn bộ bảng dữ liệu ({len(sub_c):,} bình luận)"):
                show_df = sub_c[["sentiment_label", "confidence", "like_count", "text_normalized"]].copy()
                show_df["confidence"] = (show_df["confidence"] * 100).round(2).astype(str) + "%"
                show_df.columns = ["Nhãn PhoBERT", "Độ tin cậy", "Lượt Like", "Nội dung bình luận"]
                st.dataframe(show_df, use_container_width=True, height=300, hide_index=True)

        # --- TAB 2: TÓM TẮT DUAL-STREAM (CỘNG ĐỒNG & PHỤ ĐỀ VIDEO) ---
        with tab2:
            c_pr, c_cp = st.columns(2, gap="medium")
            with c_pr:
                quotes_pos = "".join(
                    f"<div class='inner-quote inner-quote-pos'><b>👍 {int(it['like_count']):,} likes</b><br>{html.escape(str(it['text_normalized']))}</div>"
                    for it in score.get("top_positive_comments", [])
                ) or "<div class='inner-quote inner-quote-pos'>Chưa có bình luận tích cực nổi bật.</div>"
                st.markdown(f"""
                <div class="praise-box">
                    <div style="font-weight:800; color:#065f46; font-size:0.98rem; margin-bottom:0.2rem;">👍 Điểm Hài Lòng & Khen Ngợi</div>
                    <div style="font-size:0.76rem; color:#047857; margin-bottom:0.8rem;">Tổng hợp từ {dist['positive_count']:,} bình luận tích cực</div>
                    {quotes_pos}
                </div>
                """, unsafe_allow_html=True)

            with c_cp:
                quotes_neg = "".join(
                    f"<div class='inner-quote inner-quote-neg'><b>👎 {int(it['like_count']):,} likes</b><br>{html.escape(str(it['text_normalized']))}</div>"
                    for it in score.get("top_negative_comments", [])
                ) or "<div class='inner-quote inner-quote-neg'>Không có bình luận phàn nàn nổi bật.</div>"
                st.markdown(f"""
                <div class="complaint-box">
                    <div style="font-weight:800; color:#9f1239; font-size:0.98rem; margin-bottom:0.2rem;">👎 Điểm Phàn Nàn & Hạn Chế</div>
                    <div style="font-size:0.76rem; color:#be123c; margin-bottom:0.8rem;">Tổng hợp từ {dist['negative_count']:,} bình luận tiêu cực</div>
                    {quotes_neg}
                </div>
                """, unsafe_allow_html=True)

            st.markdown("<div style='height:0.9rem;'></div>", unsafe_allow_html=True)
            st.markdown("**🕒 Tóm tắt Nội dung Video theo Mốc Thời Gian (Module 2)**")
            if summary.get("has_transcript"):
                src_note = "kho phụ đề offline" if summary.get("source") == "offline_dataset" else "YouTube Transcript API"
                st.success(f"✅ Đã đọc **{summary.get('transcript_lines_count', 0)} dòng phụ đề** từ {src_note}.")
                st.markdown(f"<div class='ti-card'><div class='timeline-box'>{summary.get('summary', '')}</div></div>", unsafe_allow_html=True)
                with st.expander(f"📄 Xem phụ đề gốc ({summary.get('transcript_lines_count', 0)} dòng)"):
                    st.text(summary.get("formatted_transcript", ""))
            else:
                st.warning(f"⚠️ Không kéo được phụ đề tự động: {summary.get('error_reason', '')}")
                if summary.get("is_fallback_summary"):
                    st.info("💡 **Bản tóm tắt dự phòng (từ Tiêu đề + Mô tả + Bình luận):**")
                    st.markdown(f"<div class='ti-card'>{summary.get('summary', '')}</div>", unsafe_allow_html=True)
                manual_tr = st.text_area("Hoặc dán phụ đề thủ công vào đây:", height=110, key="manual_tr")
                if st.button("✨ Tóm tắt phụ đề vừa dán", key="btn_man_sum", type="primary") and manual_tr.strip():
                    with st.spinner("⏳ Đang tóm tắt..."):
                        man_sum = summarize_with_gemini(manual_tr, api_key=gemini_key)
                    st.markdown(f"<div class='ti-card'>{man_sum}</div>", unsafe_allow_html=True)
                    st.session_state["analysis"]["summary_res"]["summary"] = man_sum

        # --- TAB 3: CHIẾN LƯỢC (MODEL 4 V2) ---
        with tab3:
            st.markdown(f"**🎯 Đề xuất Chiến lược Video Tiếp theo — Model 4 {m4_ver} (`{m4_name}`)**")
            st.caption("Mô hình phân loại đa nhãn tự huấn luyện trên 1.636 video / 231K bình luận (2 nhánh TF-IDF NEG/POS tách từ tiếng Việt).")
            ml_preds = strategy.get("ml_strategy_predictions", [])
            if ml_preds:
                for i in range(0, len(ml_preds), 2):
                    cols = st.columns(2, gap="medium")
                    for col, p in zip(cols, ml_preds[i : i + 2]):
                        is_rec = p["recommended"]
                        c_cls = "strat-card strat-rec" if is_rec else "strat-card"
                        b_html = '<span class="b-rec">NÊN ƯU TIÊN</span>' if is_rec else '<span class="b-low">Chưa cần ưu tiên</span>'
                        f_cls = "bar-rec" if is_rec else "bar-low"
                        pct_w = max(2, min(100, int(round(p["probability"]))))
                        col.markdown(f"""
                        <div class="{c_cls}">
                            <div class="strat-head">
                                <span class="strat-name">{html.escape(p['label_name'])}</span>
                                {b_html}
                            </div>
                            <div class="bar-track"><div class="{f_cls}" style="width:{pct_w}%;"></div></div>
                            <div class="strat-nums">
                                <span>Xác suất: <b>{p['probability']}%</b></span>
                                <span>Ngưỡng kích hoạt: {p['threshold_pct']}%</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
            else:
                for adv in strategy.get("rule_based_recommendations", []):
                    st.info(adv)

            if strategy.get("llm_strategic_suggestions"):
                st.markdown("**🧠 Kế hoạch Hành động Chi tiết (LLM Advisor)**")
                st.markdown(f"<div class='ti-card'>{strategy['llm_strategic_suggestions']}</div>", unsafe_allow_html=True)

        # --- TAB 4: TRỢ LÝ HỎI ĐÁP AI (RAG) ---
        with tab4:
            llm_tag = f"{env_prov.upper()} • {env_model}" if env_key else "RAG Context Only"
            st.markdown(f"""
            <div class="rag-head">
                <div>
                    <div style="font-weight:800;font-size:0.95rem;color:#0f172a;">🤖 Trợ lý Hỏi đáp Chống Ảo Giác (Fact-Grounded RAG)</div>
                    <div style="font-size:0.76rem;color:#64748b;">Truy xuất trực tiếp từ Bản tóm tắt & Bình luận đã gán nhãn PhoBERT</div>
                </div>
                <span class="ti-badge">{html.escape(llm_tag)}</span>
            </div>
            """, unsafe_allow_html=True)

            q_cols = st.columns(3)
            quick_q = None
            if q_cols[0].button("👎 Khán giả phàn nàn gì nhất?", use_container_width=True):
                quick_q = "Khán giả chê và phàn nàn điều gì nhiều nhất trong video này?"
            if q_cols[1].button("👍 Cộng đồng khen điểm nào?", use_container_width=True):
                quick_q = "Khán giả khen và thích điều gì nhất ở video này?"
            if q_cols[2].button("📝 Tóm tắt nhanh ý chính?", use_container_width=True):
                quick_q = "Tóm tắt nhanh những nội dung chính và điểm đáng chú ý của video này?"

            for msg in st.session_state.get("chat_history", []):
                with st.chat_message(msg["role"]):
                    if msg.get("intent"):
                        st.markdown(f"<span class='rag-meta-tag'>⚡ Routing Intent: {msg['intent']}</span>", unsafe_allow_html=True)
                    st.markdown(msg["content"])
                    if msg.get("context"):
                        with st.expander("🔎 Nguồn trích dẫn xác thực (RAG Context)"):
                            st.markdown(msg["context"])

            user_q = st.chat_input("Đặt câu hỏi về nội dung video hoặc ý kiến khán giả...")
            final_q = quick_q or user_q
            if final_q:
                st.session_state["chat_history"].append({"role": "user", "content": final_q})
                bot = VideoRAGChatbot(api_key=gemini_key)
                with st.spinner("🤖 RAG đang truy xuất ngữ cảnh & tổng hợp câu trả lời..."):
                    rag_res = bot.answer_question(final_q, comments_df=c_df, video_summary=summary.get("summary", ""))
                st.session_state["chat_history"].append({
                    "role": "assistant",
                    "content": rag_res["answer"],
                    "intent": rag_res["intent"],
                    "context": rag_res["context"],
                })
                st.rerun()

        # --- TAB 5: TEST PHOBERT LIVE ---
        with tab5:
            st.markdown("**🧪 Kiểm thử Trực tiếp Mô hình PhoBERT V3**")
            test_input = st.text_area(
                "Nhập bình luận tiếng Việt bất kỳ:",
                "Tưởng chủ đề này khô khan ai ngờ xem cuốn không chê vào đâu được ❤",
                height=90,
            )
            if st.button("🔍 Dự đoán ngay", key="btn_test_single", type="primary") and predictor and test_input.strip():
                res = predictor.predict_single(test_input)
                c1, c2 = st.columns([1, 1.4], gap="medium")
                with c1:
                    st.markdown(f"""
                    <div class="ti-card">
                        <div class="ti-mini-label">Nhãn dự đoán</div>
                        <div class="ti-mini-val" style="font-size:1.35rem;">{res['label']}</div>
                        <div style="font-size:0.84rem;color:#475569;margin-top:0.25rem;">Độ tin cậy: <b>{res['confidence']*100:.2f}%</b></div>
                        <div class="cmt-norm"><b>NLP Normalized:</b> {html.escape(res['processed_text'])}</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    prob_df = pd.DataFrame({
                        "Cảm xúc": list(res["probs"].keys()),
                        "Xác suất (%)": [round(v * 100, 2) for v in res["probs"].values()],
                    })
                    fig_prob = px.bar(
                        prob_df, x="Cảm xúc", y="Xác suất (%)", text="Xác suất (%)", color="Cảm xúc",
                        color_discrete_map={"Tích cực": "#38bdf8", "Tiêu cực": "#fb7185", "Trung tính": "#94a3b8"},
                    )
                    fig_prob.update_layout(height=230, yaxis_range=[0, 110], showlegend=False, margin=dict(t=10, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
                    st.plotly_chart(fig_prob, use_container_width=True)

# ==============================================================================
# TRANG CHỜ (LANDING VIEW)
# ==============================================================================
else:
    st.markdown("#### ✨ Bắt đầu bằng cách chọn Video ở thanh bên trái rồi bấm **🔍 Phân tích AI ngay**")
    f1, f2, f3, f4 = st.columns(4, gap="medium")
    f1.markdown("""
    <div class="ti-card">
        <div style="font-size:1.4rem;margin-bottom:0.4rem;">🤖</div>
        <div style="font-weight:800;color:#0369a1;margin-bottom:0.25rem;">1. PhoBERT V3</div>
        <div style="font-size:0.82rem;color:#475569;line-height:1.5;">Phân tích cảm xúc 3 lớp, chuẩn hóa teencode/emoji/phủ định kép & tính điểm <b>S_video</b>.</div>
    </div>
    """, unsafe_allow_html=True)
    f2.markdown("""
    <div class="ti-card">
        <div style="font-size:1.4rem;margin-bottom:0.4rem;">📝</div>
        <div style="font-weight:800;color:#0891b2;margin-bottom:0.25rem;">2. Dual-Stream Summary</div>
        <div style="font-size:0.82rem;color:#475569;line-height:1.5;">Tóm tắt phụ đề theo mốc <code>[MM:SS]</code> song song với tổng hợp điểm Hài lòng & Phàn nàn.</div>
    </div>
    """, unsafe_allow_html=True)
    f3.markdown(f"""
    <div class="ti-card">
        <div style="font-size:1.4rem;margin-bottom:0.4rem;">🎯</div>
        <div style="font-weight:800;color:#0284c7;margin-bottom:0.25rem;">3. Model 4 {m4_ver}</div>
        <div style="font-size:0.82rem;color:#475569;line-height:1.5;">Phân loại đa nhãn (1.636 video / 231K cmt) đề xuất 4 nhóm chiến lược cải thiện video.</div>
    </div>
    """, unsafe_allow_html=True)
    f4.markdown("""
    <div class="ti-card">
        <div style="font-size:1.4rem;margin-bottom:0.4rem;">💬</div>
        <div style="font-weight:800;color:#0369a1;margin-bottom:0.25rem;">4. Fact-Grounded RAG</div>
        <div style="font-size:0.82rem;color:#475569;line-height:1.5;">Chatbot hỏi đáp định tuyến tự động, trả lời chống ảo giác kèm trích dẫn bình luận thực tế.</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### 🧪 Thử nhanh Tiền xử lý & PhoBERT V3 ngay tại đây")
    presets = {
        "👍 Khen thành ngữ": "Tưởng chủ đề này khô khan ai ngờ xem cuốn không chê vào đâu được ❤",
        "👎 Chê kỹ thuật": "Màn hình hơi mờ khi ra ngoài trời nắng 😡, âm thanh rè ko ưng lắm",
        "😏 Châm biếm": "Giáo sư tiến sĩ phán như đúng rồi, xem xong unfollow luôn haha",
        "❓ Trung tính": "Cho mình hỏi bài nhạc nền đoạn 02:15 tên là gì vậy bạn?",
    }
    p_cols = st.columns(4)
    if "home_sample" not in st.session_state:
        st.session_state["home_sample"] = list(presets.values())[0]
    for col, (lbl, txt) in zip(p_cols, presets.items()):
        if col.button(lbl, use_container_width=True):
            st.session_state["home_sample"] = txt

    home_text = st.text_input("Nhập bình luận cần kiểm thử:", value=st.session_state["home_sample"])
    if st.button("🔍 Phân tích nhanh", type="primary") and predictor and home_text.strip():
        res = predictor.predict_single(home_text)
        c1, c2 = st.columns([1, 1.4], gap="medium")
        with c1:
            st.markdown(f"""
            <div class="ti-card">
                <div class="ti-mini-label">Nhãn PhoBERT V3</div>
                <div class="ti-mini-val" style="font-size:1.35rem;">{res['label']}</div>
                <div style="font-size:0.84rem;color:#475569;margin-top:0.25rem;">Độ tin cậy: <b>{res['confidence']*100:.2f}%</b></div>
                <div class="cmt-norm"><b>NLP Normalized:</b> {html.escape(res['processed_text'])}</div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            prob_df = pd.DataFrame({
                "Cảm xúc": list(res["probs"].keys()),
                "Xác suất (%)": [round(v * 100, 2) for v in res["probs"].values()],
            })
            fig_h = px.bar(
                prob_df, x="Cảm xúc", y="Xác suất (%)", text="Xác suất (%)", color="Cảm xúc",
                color_discrete_map={"Tích cực": "#38bdf8", "Tiêu cực": "#fb7185", "Trung tính": "#94a3b8"},
            )
            fig_h.update_layout(height=215, yaxis_range=[0, 110], showlegend=False, margin=dict(t=8, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig_h, use_container_width=True)
