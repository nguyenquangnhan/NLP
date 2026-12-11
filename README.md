# 🎬 YouTube NLP Studio — PhoBERT V3 + RAG + Model 4 V2

Ứng dụng Web Demo cho đồ án môn **Xử lý Ngôn ngữ Tự nhiên (NLP)**: hệ thống phân tích dư luận, tóm tắt theo mốc thời gian, hỏi đáp RAG và đề xuất chiến lược nội dung cho video YouTube tiếng Việt.

---

## ✨ 4 Module Chính trong Hệ thống

| Module | Công nghệ / Mô hình | Chức năng |
| :--- | :--- | :--- |
| **Model 1 — Sentiment Analysis** | **PhoBERT V3** *(tự fine-tune, tự tải từ Hugging Face)* | Phân loại cảm xúc 3 lớp (`Tích cực` / `Tiêu cực` / `Trung tính`), xử lý teencode, emoji, phủ định kép và tính chỉ số dư luận $S_{\text{video}}$ có trọng số theo lượt like. |
| **Module 2 — Video Summarizer** | YouTube Transcript + LLM *(Gemini / Groq / OpenAI)* | Trích xuất phụ đề kèm mốc `[MM:SS]` (ưu tiên kho phụ đề offline), tóm tắt thành **Ý chính** + **Các mốc quan trọng**, có cơ chế **Fallback** từ metadata khi thiếu phụ đề. |
| **Module 3 — RAG Chatbot** | Dual-Retrieval + Metadata Filter | Định tuyến câu hỏi tự động sang Nội dung Video hoặc Bình luận Khen/Chê nhiều lượt thích nhất để trả lời có dẫn chứng. |
| **Model 4 V2 — Strategy Engine** | **Calibrated LinearSVC (OvR)** *(tự huấn luyện trên 1.636 video / 231K bình luận)* | Dự đoán xác suất đa nhãn cho 4 nhóm chiến lược hành động (`production_quality`, `ads_objectivity`, `depth_factcheck`, `strengths_part2`) + trích xuất cụm từ khen/chê nổi bật. |

---

## 🚀 Hướng dẫn Tải về và Chạy Demo

### Yêu cầu hệ thống
* **Python 3.10 – 3.12** (khuyên dùng Python 3.12)
* Kết nối Internet ở lần chạy đầu tiên để tự động tải trọng số **PhoBERT V3 (~540 MB)** từ Hugging Face (`nhanne/youtube-nlp-phobert-app`). *(Model 4 V2 `strategy_model.joblib` và kho dữ liệu demo đã có sẵn trong repo).*

### Bước 1: Clone dự án từ GitHub
```bash
git clone https://github.com/nguyenquangnhan/NLP.git
cd NLP
```

### Bước 2: (Khuyên dùng) Tạo môi trường ảo & Cài đặt thư viện
**Trên Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Trên macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 3: Cấu hình API Key (cho Module 2 Tóm tắt & Module 3 RAG Chatbot)
1. Sao chép file `.env.example` thành `.env`:
   ```powershell
   copy .env.example .env
   ```
   *(Trên macOS/Linux: `cp .env.example .env`)*
2. Mở file `.env` và điền **1 trong 3** API Key miễn phí/có sẵn:
   * `GEMINI_API_KEY=...` (lấy miễn phí tại [Google AI Studio](https://aistudio.google.com/app/apikey))
   * `GROQ_API_KEY=...` (lấy miễn phí tại [Groq Console](https://console.groq.com/keys))
   * `OPENAI_API_KEY=...` (tùy chọn)

*(Bạn cũng có thể bỏ qua bước tạo `.env` và dán trực tiếp API Key vào mục **⚙️ Tham số & API Key** trên thanh bên trái giao diện Web).*

### Bước 4: Khởi chạy Web Demo
```bash
streamlit run app.py
```
*(Hoặc trên Windows có thể click đúp vào file `run_demo.bat`.)*

* Lần chạy đầu tiên, hệ thống sẽ **tự động tải PhoBERT V3 từ Hugging Face** về thư mục `model/phobert_youtube_sentiment_v3/` (mất khoảng 1–2 phút tùy mạng; các lần chạy sau nạp trực tiếp từ ổ cứng trong vài giây).
* Trình duyệt sẽ tự động mở tại địa chỉ: **`http://localhost:8501`**

---

## 📁 Cấu trúc Thư mục
```text
NLP/
├── app.py                      # Giao diện chính Streamlit (YouTube NLP Studio)
├── phobert_predictor.py        # Model 1: Tiền xử lý tiếng Việt & suy luận PhoBERT V3
├── video_sentiment_scorer.py   # Tính chỉ số dư luận S_video có trọng số lượt like
├── transcript_summarizer.py    # Module 2: Kéo phụ đề & tóm tắt video (có Fallback)
├── rag_chatbot.py              # Module 3: Dual-Retrieval RAG Chatbot
├── strategy_engine.py          # Module 4: Dự đoán chiến lược đa nhãn (Model 4 V2)
├── llm_client.py               # Client gọi đa nhà cung cấp LLM (Gemini / Groq / OpenAI)
├── model/
│   └── strategy_model.joblib   # Trọng số Model 4 V2 (Calibrated LinearSVC, 3.9 MB)
├── data/                       # Kho dữ liệu Demo (videos, comments, 52 transcripts offline)
├── .streamlit/config.toml      # Cấu hình theme giao diện
├── .env.example                # File mẫu cấu hình API Key
├── requirements.txt            # Danh sách thư viện Python
└── run_demo.bat                # Script khởi chạy nhanh 1 chạm trên Windows
```
