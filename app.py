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

from phobert_predictor import PhoBERTSentimentPredictor, resolve_model_dir, HAS_PYVI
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
# CẤU HÌNH TRANG STREAMLIT
# ==============================================================================
st.set_page_config(
    page_title="YouTube NLP Studio | PhoBERT V3 + RAG + Model 4 V2",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==============================================================================
# MODERN STUDIO CSS (Plus Jakarta Sans + Clean Cards + Pill Tabs)
# ==============================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Giảm khoảng trống thừa trên cùng */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1380px;
    }

    /* Sidebar gọn & sang */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #e2e8f0;
    }
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem !important;
    }

    /* Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0f172a 0%, #1e293b 55%, #1e3a8a 100%);
        border-radius: 18px;
        padding: 1.65rem 2rem;
        color: #f8fafc;
        margin-bottom: 1.4rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 10px 30px -12px rgba(15, 23, 42, 0.35);
    }
    .hero-banner::after {
        content: "";
        position: absolute;
        top: -40px; right: -40px;
        width: 240px; height: 240px;
        background: radial-gradient(circle, rgba(239,68,68,0.28) 0%, rgba(37,99,235,0.0) 70%);
        pointer-events: none;
    }
    .hero-top {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }
    .yt-badge {
        background: #ef4444;
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        padding: 0.22rem 0.6rem;
        border-radius: 999px;
        text-transform: uppercase;
    }
    .hero-title {
        margin: 0;
        font-size: 1.72rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: #ffffff;
        line-height: 1.25;
    }
    .hero-sub {
        margin: 0.35rem 0 0.9rem 0;
        color: #cbd5e1;
        font-size: 0.94rem;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .status-pill {
        background: rgba(255, 255, 255, 0.10);
        border: 1px solid rgba(255, 255, 255, 0.16);
        backdrop-filter: blur(6px);
        color: #f1f5f9;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
    }

    /* Card hệ thống */
    .studio-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem 1.25rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.9rem;
    }

    /* KPI Strip */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.55rem;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.8rem;
        color: #64748b;
        margin-top: 0.25rem;
    }
    .kpi-pos { border-top: 3px solid #10b981; }
    .kpi-neg { border-top: 3px solid #ef4444; }
    .kpi-neu { border-top: 3px solid #6366f1; }
    .kpi-score { border-top: 3px solid #2563eb; }

    /* Verdict Box */
    .verdict-box {
        padding: 1.2rem 1.3rem;
        border-radius: 14px;
        border: 1.5px solid;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        margin-bottom: 0.9rem;
    }
    .verdict-pos { background: linear-gradient(135deg, #ecfdf5 0%, #f0fdf4 100%); border-color: #34d399; color: #065f46; }
    .verdict-neg { background: linear-gradient(135deg, #fef2f2 0%, #fff1f2 100%); border-color: #f87171; color: #991b1b; }
    .verdict-mix { background: linear-gradient(135deg, #fffbeb 0%, #fefce8 100%); border-color: #fbbf24; color: #92400e; }
    .verdict-title { font-size: 1.25rem; font-weight: 800; margin: 0; }
    .verdict-meta { font-size: 0.88rem; opacity: 0.9; margin-top: 0.2rem; }
    .verdict-badge {
        font-size: 1.45rem;
        font-weight: 800;
        padding: 0.45rem 0.9rem;
        border-radius: 12px;
        background: rgba(255,255,255,0.75);
        white-space: nowrap;
    }

    /* Meta chips */
    .meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.7rem;
    }
    .meta-chip {
        background: #f1f5f9;
        color: #334155;
        border: 1px solid #e2e8f0;
        font-size: 0.8rem;
        font-weight: 600;
        padding: 0.28rem 0.68rem;
        border-radius: 8px;
    }

    /* Comment Cards */
    .comment-card {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        margin-bottom: 0.65rem;
        border: 1px solid #e2e8f0;
        border-left: 4px solid;
        background-color: #ffffff;
        color: #1e293b;
        font-size: 0.92rem;
        line-height: 1.5;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .card-pos { border-left-color: #10b981; }
    .card-neg { border-left-color: #ef4444; }
    .cmt-meta {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.35rem;
        font-size: 0.78rem;
        font-weight: 700;
    }
    .like-pill-pos { background: #ecfdf5; color: #047857; padding: 0.15rem 0.55rem; border-radius: 999px; }
    .like-pill-neg { background: #fef2f2; color: #b91c1c; padding: 0.15rem 0.55rem; border-radius: 999px; }

    /* Strategy Action Cards (Model 4 V2) */
    .strat-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1rem 1.15rem;
        margin-bottom: 0.8rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .strat-rec {
        border: 1.5px solid #2563eb;
        background: linear-gradient(180deg, #eff6ff 0%, #ffffff 42%);
    }
    .strat-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.6rem;
        margin-bottom: 0.55rem;
    }
    .strat-name { font-weight: 700; font-size: 0.95rem; color: #0f172a; }
    .badge-rec {
        background: #2563eb;
        color: #ffffff;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .badge-low {
        background: #f1f5f9;
        color: #64748b;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        white-space: nowrap;
    }
    .bar-track {
        width: 100%;
        height: 8px;
        background: #e2e8f0;
        border-radius: 999px;
        overflow: hidden;
        margin: 0.45rem 0;
    }
    .bar-fill-rec { height: 100%; background: linear-gradient(90deg, #2563eb, #6366f1); border-radius: 999px; }
    .bar-fill-low { height: 100%; background: #94a3b8; border-radius: 999px; }
    .strat-nums { font-size: 0.8rem; color: #475569; display: flex; justify-content: space-between; }

    /* Feature Cards trên trang chờ */
    .feat-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.15rem;
        height: 100%;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .feat-icon {
        width: 38px; height: 38px;
        border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.2rem;
        margin-bottom: 0.65rem;
    }
    .feat-title { font-size: 0.96rem; font-weight: 700; color: #0f172a; margin-bottom: 0.3rem; }
    .feat-desc { font-size: 0.84rem; color: #475569; line-height: 1.5; margin: 0; }

    /* Pill-style Streamlit Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #f1f5f9;
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 9px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
        font-size: 0.88rem !important;
        color: #475569 !important;
        background: transparent !important;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08) !important;
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }

    /* Summary container */
    .summary-box {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 1.35rem 1.5rem;
        line-height: 1.65;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# CACHE TẢI MODEL PHOBERT, STRATEGY ENGINE & KHO DỮ LIỆU DEMO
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
    return ContentStrategyEngine(top_n_keywords=5)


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

m4_ver = (strategy_engine.bundle or {}).get("version", "v1").upper()
m4_name = (strategy_engine.bundle or {}).get("model_name", "N/A")

with st.sidebar:
    st.markdown("### 🎬 YouTube NLP Studio")
    st.caption("Cấu hình nguồn video & tham số phân tích")

    # Nguồn video đưa lên đầu cho thao tác nhanh
    mode = st.radio(
        "Nguồn dữ liệu:",
        ["📂 Kho Video Demo", "🔗 Dán Link YouTube (Live)"],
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
                f"{'🎬 ' if r['has_sub'] else ''}[{r['topic']}] {str(r['title'])[:52]} ({int(r['n_cmt'])} cmt)": r["video_id"]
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

    run_btn = st.button("🚀 Phân tích Video ngay", type="primary", use_container_width=True)

    st.divider()

    with st.expander("⚙️ Tham số & API Key", expanded=False):
        tau = st.slider("Ngưỡng phán đoán Video (τ)", 0.05, 0.40, 0.15, 0.05, help="S_video > τ → Tích cực | S_video < -τ → Tiêu cực")
        if env_key:
            st.caption(f"🟢 Đã nạp API từ `.env`: `{env_prov.upper()} • {env_model}`")
        gemini_key = st.text_input(
            "Ghi đè API Key (tùy chọn):",
            value="",
            type="password",
            help="Để trống sẽ tự dùng key trong Demo/.env. Hỗ trợ Groq, Gemini, OpenAI.",
        )

    with st.expander("🖥️ Trạng thái Mô hình", expanded=True):
        if predictor:
            st.markdown(f"✅ **Model 1 (PhoBERT V3)**  \n`{str(predictor.device).upper()}` · `pyvi: {'Bật' if HAS_PYVI else 'Tắt'}` · `neg_alpha={predictor.neg_alpha}`")
        else:
            st.error("❌ Chưa tìm thấy PhoBERT trong `Demo/model/`")

        if strategy_engine.bundle:
            st.markdown(f"✅ **Model 4 ({m4_ver} • {m4_name})**  \n4 nhãn chiến lược · `strategy_model.joblib`")
        else:
            st.warning("⚠️ Chưa nạp được `strategy_model.joblib`")

# ==============================================================================
# HERO BANNER
# ==============================================================================
llm_badge = f"{env_prov.upper()} ({env_model})" if env_key else "Chưa cấu hình API Key"
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-top">
        <span class="yt-badge">YouTube NLP Studio</span>
    </div>
    <h1 class="hero-title">Phân tích Dư luận, Tóm tắt & Chiến lược Nội dung YouTube</h1>
    <p class="hero-sub">Nền tảng tích hợp 4 module NLP tiếng Việt: Cảm xúc bình luận, Tóm tắt theo mốc thời gian, Hỏi đáp RAG & Đề xuất chiến lược sáng tạo.</p>
    <div class="pill-row">
        <span class="status-pill">🤖 Model 1: PhoBERT V3</span>
        <span class="status-pill">📝 Module 2: Summarizer</span>
        <span class="status-pill">💬 Module 3: Dual-Retrieval RAG</span>
        <span class="status-pill">🎯 Model 4 {m4_ver}: {m4_name}</span>
        <span class="status-pill">⚡ LLM: {html.escape(llm_badge)}</span>
    </div>
</div>
""", unsafe_allow_html=True)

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
            progress = st.progress(0, text="🤖 PhoBERT V3 đang phân tích cảm xúc bình luận...")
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

            with st.spinner("📝 Module 2 đang xử lý phụ đề & tóm tắt video..."):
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
# HIỂN THỊ KẾT QUẢ PHÂN TÍCH
# ==============================================================================
analysis = st.session_state.get("analysis")

if analysis:
    meta = analysis["video_meta"]
    c_df = analysis["comments_df"]
    score = analysis["score_res"]
    summary = analysis["summary_res"]
    strategy = analysis["strategy_res"]
    dist = score["distribution"]

    # 1. KPI STRIP (4 thẻ chỉ số tổng quan)
    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"""
    <div class="kpi-card kpi-score">
        <div class="kpi-label">Chỉ số Dư luận (S_video)</div>
        <div class="kpi-value">{score['s_video']:+.4f}</div>
        <div class="kpi-sub">Ngưỡng phán đoán τ = ±{tau}</div>
    </div>
    """, unsafe_allow_html=True)
    k2.markdown(f"""
    <div class="kpi-card kpi-neu">
        <div class="kpi-label">Tổng bình luận phân tích</div>
        <div class="kpi-value">{score['total_comments']:,}</div>
        <div class="kpi-sub">Tổng lượt thích: {score.get('total_likes', 0):,}</div>
    </div>
    """, unsafe_allow_html=True)
    k3.markdown(f"""
    <div class="kpi-card kpi-pos">
        <div class="kpi-label">Bình luận Tích cực</div>
        <div class="kpi-value" style="color:#059669;">{dist['positive_pct']}%</div>
        <div class="kpi-sub">{dist['positive_count']:,} bình luận khen / ủng hộ</div>
    </div>
    """, unsafe_allow_html=True)
    k4.markdown(f"""
    <div class="kpi-card kpi-neg">
        <div class="kpi-label">Bình luận Tiêu cực</div>
        <div class="kpi-value" style="color:#dc2626;">{dist['negative_pct']}%</div>
        <div class="kpi-sub">{dist['negative_count']:,} bình luận chê / góp ý</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # 2. VIDEO PLAYER + VERDICT & DONUT CHART
    col_vid, col_verdict = st.columns([1.08, 1.15], gap="large")
    with col_vid:
        st.markdown(f"#### {meta.get('title', 'Video YouTube')}")
        vid_url = meta.get("video_url") or f"https://www.youtube.com/watch?v={analysis['video_id']}"
        st.video(vid_url)
        has_tr_chip = "📝 Có phụ đề" if summary.get("has_transcript") else "📄 Tóm tắt dự phòng"
        st.markdown(f"""
        <div class="meta-row">
            <span class="meta-chip">📺 {html.escape(str(meta.get('channel_title', 'N/A'))[:28])}</span>
            <span class="meta-chip">🏷️ {html.escape(str(meta.get('topic', 'N/A')))}</span>
            <span class="meta-chip">{has_tr_chip}</span>
        </div>
        """, unsafe_allow_html=True)

    with col_verdict:
        st.markdown("#### 🎯 Kết luận Dư luận (Model 1 — PhoBERT V3)")
        box_cls = "verdict-pos" if score["color"] == "green" else ("verdict-neg" if score["color"] == "red" else "verdict-mix")
        st.markdown(f"""
        <div class="verdict-box {box_cls}">
            <div>
                <div class="verdict-title">{score['icon']} {score['verdict']}</div>
                <div class="verdict-meta">Trung tính: <b>{dist['neutral_pct']}%</b> ({dist['neutral_count']} cmt) · Có trọng số theo lượt like</div>
            </div>
            <div class="verdict-badge">{score['s_video']:+.3f}</div>
        </div>
        """, unsafe_allow_html=True)

        fig = go.Figure(data=[go.Pie(
            labels=["Tích cực", "Tiêu cực", "Trung tính"],
            values=[dist["positive_count"], dist["negative_count"], dist["neutral_count"]],
            hole=0.60,
            marker=dict(colors=["#10b981", "#ef4444", "#94a3b8"], line=dict(color="#ffffff", width=2)),
            textinfo="percent",
            textfont=dict(size=13, family="Plus Jakarta Sans"),
            hovertemplate="<b>%{label}</b><br>Số lượng: %{value} cmt (%{percent})<extra></extra>",
        )])
        fig.update_layout(
            height=275,
            margin=dict(t=12, b=28, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", yanchor="bottom", y=-0.16, xanchor="center", x=0.5),
            annotations=[dict(
                text=f"<b>{score['total_comments']}</b><br><span style='font-size:11px;color:#64748b'>bình luận</span>",
                x=0.5, y=0.5, font_size=18, showarrow=False, font_color="#0f172a"
            )],
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)

    # 3. 5 TABS CHỨC NĂNG
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Chi tiết Cảm xúc",
        "📝 Tóm tắt Video",
        "🎯 Chiến lược (Model 4 V2)",
        "🤖 Chatbot RAG",
        "🧪 Test PhoBERT Live",
    ])

    # --- TAB 1: CHI TIẾT CẢM XÚC ---
    with tab1:
        c_pos, c_neg = st.columns(2, gap="medium")
        with c_pos:
            st.markdown("##### 🟢 Top Bình luận Tích cực ảnh hưởng nhất")
            top_pos = score.get("top_positive_comments", [])
            if top_pos:
                for item in top_pos:
                    safe_txt = html.escape(str(item["text_normalized"]))
                    st.markdown(f"""
                    <div class="comment-card card-pos">
                        <div class="cmt-meta">
                            <span style="color:#059669;">Tích cực</span>
                            <span class="like-pill-pos">👍 {int(item['like_count']):,} likes</span>
                        </div>
                        {safe_txt}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.caption("Không có bình luận tích cực nổi bật.")

        with c_neg:
            st.markdown("##### 🔴 Top Bình luận Tiêu cực ảnh hưởng nhất")
            top_neg = score.get("top_negative_comments", [])
            if top_neg:
                for item in top_neg:
                    safe_txt = html.escape(str(item["text_normalized"]))
                    st.markdown(f"""
                    <div class="comment-card card-neg">
                        <div class="cmt-meta">
                            <span style="color:#dc2626;">Tiêu cực</span>
                            <span class="like-pill-neg">👎 {int(item['like_count']):,} likes</span>
                        </div>
                        {safe_txt}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.caption("Không có bình luận tiêu cực nổi bật.")

        st.markdown("##### 📋 Danh sách toàn bộ bình luận đã chấm điểm")
        filter_sent = st.multiselect(
            "Lọc theo nhãn PhoBERT:",
            ["Tích cực", "Tiêu cực", "Trung tính"],
            default=["Tích cực", "Tiêu cực", "Trung tính"],
        )
        show_df = c_df[c_df["sentiment_label"].isin(filter_sent)][
            ["sentiment_label", "confidence", "like_count", "text_normalized"]
        ].sort_values(by="like_count", ascending=False).copy()
        show_df["confidence"] = (show_df["confidence"] * 100).round(2).astype(str) + "%"
        show_df.columns = ["Nhãn PhoBERT", "Độ tin cậy", "Lượt Like", "Nội dung bình luận"]
        st.dataframe(show_df, use_container_width=True, height=340, hide_index=True)

    # --- TAB 2: TÓM TẮT VIDEO ---
    with tab2:
        st.markdown("##### 📝 Bản Tóm tắt Nội dung Video (Module 2)")
        if summary.get("has_transcript"):
            src_note = "kho phụ đề offline" if summary.get("source") == "offline_dataset" else "YouTube Transcript API"
            st.success(f"✅ Đã trích xuất **{summary.get('transcript_lines_count', 0)} dòng phụ đề** kèm mốc thời gian từ {src_note}.")
            st.markdown(f"<div class='summary-box'>{summary.get('summary', '')}</div>", unsafe_allow_html=True)
            with st.expander(f"📄 Xem toàn bộ phụ đề gốc ({summary.get('transcript_lines_count', 0)} dòng)"):
                st.text(summary.get("formatted_transcript", ""))
        else:
            st.warning(f"⚠️ Không kéo được phụ đề tự động: {summary.get('error_reason', '')}")
            if summary.get("is_fallback_summary"):
                st.info("💡 **Bản tóm tắt dự phòng (từ Tiêu đề + Mô tả + Bình luận):**")
                st.markdown(f"<div class='summary-box'>{summary.get('summary', '')}</div>", unsafe_allow_html=True)
            manual_tr = st.text_area("Hoặc dán phụ đề thủ công vào đây:", height=120, key="manual_tr")
            if st.button("✨ Tóm tắt phụ đề vừa dán", key="btn_man_sum", type="primary") and manual_tr.strip():
                with st.spinner("⏳ Đang tóm tắt..."):
                    man_sum = summarize_with_gemini(manual_tr, api_key=gemini_key)
                st.markdown(f"<div class='summary-box'>{man_sum}</div>", unsafe_allow_html=True)
                st.session_state["analysis"]["summary_res"]["summary"] = man_sum

    # --- TAB 3: CHIẾN LƯỢC (MODEL 4 V2) ---
    with tab3:
        st.markdown(f"##### 🎯 Đề xuất Chiến lược Video Tiếp theo — Model 4 {m4_ver} (`{m4_name}`)")
        ml_preds = strategy.get("ml_strategy_predictions", [])
        if ml_preds:
            st.caption("Dự đoán xác suất đa nhãn trực tiếp từ mô hình tự huấn luyện trên 1.636 video / 231K bình luận (2 nhánh TF-IDF NEG/POS tách từ tiếng Việt).")
            # Lưới 2x2 thẻ chiến lược
            for i in range(0, len(ml_preds), 2):
                cols = st.columns(2, gap="medium")
                for col, p in zip(cols, ml_preds[i : i + 2]):
                    is_rec = p["recommended"]
                    card_cls = "strat-card strat-rec" if is_rec else "strat-card"
                    badge_html = '<span class="badge-rec">NÊN ƯU TIÊN</span>' if is_rec else '<span class="badge-low">Chưa cần ưu tiên</span>'
                    fill_cls = "bar-fill-rec" if is_rec else "bar-fill-low"
                    pct_w = max(2, min(100, int(round(p["probability"]))))
                    col.markdown(f"""
                    <div class="{card_cls}">
                        <div class="strat-header">
                            <span class="strat-name">{html.escape(p['label_name'])}</span>
                            {badge_html}
                        </div>
                        <div class="bar-track"><div class="{fill_cls}" style="width:{pct_w}%;"></div></div>
                        <div class="strat-nums">
                            <span>Xác suất dự đoán: <b>{p['probability']}%</b></span>
                            <span>Ngưỡng kích hoạt: {p['threshold_pct']}%</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            for adv in strategy.get("rule_based_recommendations", []):
                st.info(adv)

        if strategy.get("llm_strategic_suggestions"):
            st.markdown("##### 🧠 Kế hoạch Hành động Chi tiết (LLM Advisor)")
            st.markdown(f"<div class='summary-box'>{strategy['llm_strategic_suggestions']}</div>", unsafe_allow_html=True)

        st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
        col_p, col_n = st.columns(2, gap="medium")
        with col_p:
            st.markdown("##### 🌟 Top Cụm từ được Khen nhiều nhất")
            praised = strategy.get("top_praised_aspects", [])
            if praised:
                fig_p = px.bar(
                    pd.DataFrame(praised), x="importance_score", y="phrase",
                    orientation="h", color_discrete_sequence=["#10b981"],
                )
                fig_p.update_layout(
                    height=260, yaxis=dict(autorange="reversed", title=""),
                    xaxis=dict(title="Trọng số TF-IDF"), margin=dict(t=8, b=8, l=8, r=8),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_p, use_container_width=True)
            else:
                st.caption("Chưa đủ cụm từ nổi bật.")
        with col_n:
            st.markdown("##### ⚠️ Top Cụm từ bị Chê nhiều nhất")
            criticized = strategy.get("top_criticized_aspects", [])
            if criticized:
                fig_n = px.bar(
                    pd.DataFrame(criticized), x="importance_score", y="phrase",
                    orientation="h", color_discrete_sequence=["#ef4444"],
                )
                fig_n.update_layout(
                    height=260, yaxis=dict(autorange="reversed", title=""),
                    xaxis=dict(title="Trọng số TF-IDF"), margin=dict(t=8, b=8, l=8, r=8),
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_n, use_container_width=True)
            else:
                st.caption("Chưa đủ cụm từ nổi bật.")

    # --- TAB 4: CHATBOT RAG ---
    with tab4:
        st.markdown("##### 🤖 Chatbot RAG Hỏi Đáp Video & Dư luận (Dual-Retrieval)")
        st.caption("Tự động định tuyến câu hỏi sang Nội dung Video hoặc Bình luận Khen/Chê nhiều lượt thích nhất để trả lời có dẫn chứng.")
        q_cols = st.columns(3)
        quick_q = None
        if q_cols[0].button("👎 Khán giả chê điều gì nhiều nhất?", use_container_width=True):
            quick_q = "Khán giả chê điều gì nhiều nhất trong video này?"
        if q_cols[1].button("👍 Khán giả khen điểm nào nhất?", use_container_width=True):
            quick_q = "Khán giả khen và thích điều gì nhất ở video này?"
        if q_cols[2].button("📝 Tóm lược ý chính video?", use_container_width=True):
            quick_q = "Video này nói về những nội dung chính gì?"

        for msg in st.session_state.get("chat_history", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg.get("context"):
                    with st.expander(f"🔎 Ngữ cảnh RAG trích xuất (Intent: `{msg['intent']}`)"):
                        st.markdown(msg["context"])

        user_q = st.chat_input("Hỏi bất cứ điều gì về nội dung video hoặc dư luận khán giả...")
        final_q = quick_q or user_q
        if final_q:
            st.session_state["chat_history"].append({"role": "user", "content": final_q})
            bot = VideoRAGChatbot(api_key=gemini_key)
            with st.spinner("🤖 RAG đang truy xuất & tổng hợp câu trả lời..."):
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
        st.markdown("##### 🧪 Kiểm thử Trực tiếp Mô hình PhoBERT V3")
        test_input = st.text_area(
            "Nhập một bình luận tiếng Việt bất kỳ:",
            "Tưởng chủ đề này khô khan ai ngờ xem cuốn không chê vào đâu được",
            height=90,
        )
        if st.button("🔍 Dự đoán ngay", key="btn_test_single", type="primary") and predictor and test_input.strip():
            res = predictor.predict_single(test_input)
            c1, c2 = st.columns([1, 1.4], gap="large")
            with c1:
                st.success(f"**Kết quả:** `{res['label']}`  \nĐộ tin cậy: **`{res['confidence']*100:.2f}%`**")
                st.caption(f"Sau tiền xử lý: `{res['processed_text']}`")
            with c2:
                prob_df = pd.DataFrame({
                    "Cảm xúc": list(res["probs"].keys()),
                    "Xác suất (%)": [round(v * 100, 2) for v in res["probs"].values()],
                })
                fig_prob = px.bar(
                    prob_df, x="Cảm xúc", y="Xác suất (%)", text="Xác suất (%)", color="Cảm xúc",
                    color_discrete_map={"Tích cực": "#10b981", "Tiêu cực": "#ef4444", "Trung tính": "#94a3b8"},
                )
                fig_prob.update_layout(height=250, yaxis_range=[0, 108], showlegend=False, margin=dict(t=10, b=10))
                st.plotly_chart(fig_prob, use_container_width=True)

# ==============================================================================
# TRANG CHỜ (LANDING VIEW KHI CHƯA CHẠY PHÂN TÍCH)
# ==============================================================================
else:
    st.markdown("#### ✨ Kiến trúc 4 Module NLP trong Hệ thống")
    f1, f2, f3, f4 = st.columns(4, gap="medium")
    f1.markdown("""
    <div class="feat-card">
        <div class="feat-icon" style="background:#eff6ff; color:#2563eb;">🤖</div>
        <div class="feat-title">Model 1: PhoBERT V3</div>
        <p class="feat-desc">Phân loại cảm xúc 3 lớp (POS/NEG/NEU) kèm chuẩn hóa teencode, emoji, phủ định kép và tính điểm dư luận <b>S_video</b>.</p>
    </div>
    """, unsafe_allow_html=True)
    f2.markdown("""
    <div class="feat-card">
        <div class="feat-icon" style="background:#ecfdf5; color:#059669;">📝</div>
        <div class="feat-title">Module 2: Tóm tắt Video</div>
        <p class="feat-desc">Trích xuất phụ đề theo mốc thời gian <code>[MM:SS]</code> và tóm tắt thành Ý chính + Mốc quan trọng (có cơ chế Fallback).</p>
    </div>
    """, unsafe_allow_html=True)
    f3.markdown("""
    <div class="feat-card">
        <div class="feat-icon" style="background:#f5f3ff; color:#7c3aed;">💬</div>
        <div class="feat-title">Module 3: RAG Chatbot</div>
        <p class="feat-desc">Cơ chế Dual-Retrieval tự định tuyến truy vấn sang Nội dung Video hoặc Bình luận Khen/Chê nhiều like nhất.</p>
    </div>
    """, unsafe_allow_html=True)
    f4.markdown(f"""
    <div class="feat-card">
        <div class="feat-icon" style="background:#fef2f2; color:#dc2626;">🎯</div>
        <div class="feat-title">Model 4 {m4_ver}: Chiến lược</div>
        <p class="feat-desc">Phân loại đa nhãn tự huấn luyện trên 1.636 video / 231K bình luận, đề xuất 4 nhóm hành động cải thiện video tiếp theo.</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)

    # Sandbox thử nhanh PhoBERT V3 ngay trên trang chủ
    st.markdown("#### 🧪 Thử nhanh PhoBERT V3 (hoặc chọn Video ở thanh bên trái để phân tích đầy đủ)")
    presets = {
        "👍 Khen thành ngữ": "Tưởng chủ đề này khô khan ai ngờ xem cuốn không chê vào đâu được ❤",
        "👎 Chê kỹ thuật": "Nói dài dòng buồn ngủ, âm thanh rè quá nghe nhức đầu",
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
        c1, c2 = st.columns([1, 1.5], gap="large")
        with c1:
            st.markdown(f"""
            <div class="studio-card">
                <div class="kpi-label">Nhãn PhoBERT V3</div>
                <div class="kpi-value">{res['label']}</div>
                <div class="kpi-sub">Độ tin cậy: <b>{res['confidence']*100:.2f}%</b></div>
                <div class="kpi-sub" style="margin-top:0.5rem;">Sau tiền xử lý: <code>{html.escape(res['processed_text'])}</code></div>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            prob_df = pd.DataFrame({
                "Cảm xúc": list(res["probs"].keys()),
                "Xác suất (%)": [round(v * 100, 2) for v in res["probs"].values()],
            })
            fig_h = px.bar(
                prob_df, x="Cảm xúc", y="Xác suất (%)", text="Xác suất (%)", color="Cảm xúc",
                color_discrete_map={"Tích cực": "#10b981", "Tiêu cực": "#ef4444", "Trung tính": "#94a3b8"},
            )
            fig_h.update_layout(height=220, yaxis_range=[0, 108], showlegend=False, margin=dict(t=8, b=8))
            st.plotly_chart(fig_h, use_container_width=True)
