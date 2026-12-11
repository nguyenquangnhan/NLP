import os
import re
import requests
import pandas as pd
from typing import Dict, List, Optional

"""
MODULE RAG CHATBOT HỎI ĐÁP VIDEO & DƯ LUẬN (MODULE 3)
Cơ chế Dual-Retrieval:
1. Khi hỏi về NỘI DUNG VIDEO: Truy xuất từ Bản Tóm tắt & Transcript.
2. Khi hỏi về Ý KIẾN KHÁN GIẢ (Khen/Chê/Tranh cãi): Tự động lọc metadata (sentiment = NEG/POS) và ưu tiên bình luận nhiều like nhất.
3. Tổng hợp câu trả lời qua Gemini API kèm trích dẫn chứng minh.
"""

class VideoRAGChatbot:
    def __init__(self, api_key: Optional[str] = None, model: str = "gemini-1.5-flash"):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model

    def detect_query_intent(self, question: str) -> str:
        """Phân loại câu hỏi để định tuyến truy vấn (Routing)."""
        q = question.lower()
        if any(w in q for w in ['chê', 'phàn nàn', 'bức xúc', 'lỗi', 'dở', 'tệ', 'kém', 'sai', 'không thích', 'ghét', 'phản đối']):
            return 'AUDIENCE_NEGATIVE'
        elif any(w in q for w in ['khen', 'thích', 'đỉnh', 'hay', 'ủng hộ', 'tuyệt', 'tích cực', 'hài lòng']):
            return 'AUDIENCE_POSITIVE'
        elif any(w in q for w in ['khán giả', 'bình luận', 'người xem', 'dư luận', 'comment', 'đánh giá']):
            return 'AUDIENCE_GENERAL'
        else:
            return 'VIDEO_CONTENT'

    def retrieve_context(self, question: str, 
                         comments_df: Optional[pd.DataFrame] = None, 
                         video_summary: str = "", 
                         top_k: int = 5) -> Dict:
        """Truy xuất các đoạn ngữ cảnh liên quan nhất dựa vào intent."""
        intent = self.detect_query_intent(question)
        context_parts = []
        retrieved_comments = []

        # 1. Truy xuất ý kiến khán giả tiêu cực
        if intent == 'AUDIENCE_NEGATIVE' and comments_df is not None:
            neg_df = comments_df[comments_df['sentiment'] == 0]
            # Sắp xếp theo like_count giảm dần để lấy bình luận có sức nặng nhất
            if 'like_count' in neg_df.columns:
                neg_df = neg_df.sort_values(by='like_count', ascending=False)
            
            top_neg = neg_df.head(top_k)
            context_parts.append("### CÁC BÌNH LUẬN TIÊU CỰC / CHÊ NỔI BẬT NHẤT:")
            for idx, r in top_neg.iterrows():
                like = r.get('like_count', 0)
                txt = r.get('text_normalized', '')
                context_parts.append(f"- [Lượt thích: {like}] \"{txt}\"")
                retrieved_comments.append({'text': txt, 'like_count': like, 'sentiment': 'Negative'})

        # 2. Truy xuất ý kiến khán giả tích cực
        elif intent == 'AUDIENCE_POSITIVE' and comments_df is not None:
            pos_df = comments_df[comments_df['sentiment'] == 1]
            if 'like_count' in pos_df.columns:
                pos_df = pos_df.sort_values(by='like_count', ascending=False)
            
            top_pos = pos_df.head(top_k)
            context_parts.append("### CÁC BÌNH LUẬN TÍCH CỰC / KHEN NỔI BẬT NHẤT:")
            for idx, r in top_pos.iterrows():
                like = r.get('like_count', 0)
                txt = r.get('text_normalized', '')
                context_parts.append(f"- [Lượt thích: {like}] \"{txt}\"")
                retrieved_comments.append({'text': txt, 'like_count': like, 'sentiment': 'Positive'})

        # 3. Mặc định truy xuất nội dung video hoặc tổng quan
        else:
            if video_summary:
                context_parts.append("### BẢN TÓM TẮT NỘI DUNG VIDEO:")
                context_parts.append(video_summary)
            if comments_df is not None:
                # Lấy 2 câu tích cực + 2 câu tiêu cực nhiều like nhất làm bối cảnh chung
                pos_sample = comments_df[comments_df['sentiment'] == 1].sort_values(by='like_count', ascending=False).head(2)
                neg_sample = comments_df[comments_df['sentiment'] == 0].sort_values(by='like_count', ascending=False).head(2)
                context_parts.append("\n### Ý KIẾN KHÁN GIẢ TIÊU BIỂU:")
                for _, r in pos_sample.iterrows():
                    context_parts.append(f"- (Khen) \"{r.get('text_normalized', '')}\"")
                for _, r in neg_sample.iterrows():
                    context_parts.append(f"- (Chê) \"{r.get('text_normalized', '')}\"")

        return {
            'intent': intent,
            'context_text': "\n".join(context_parts),
            'retrieved_comments': retrieved_comments
        }

    def answer_question(self, question: str, 
                        comments_df: Optional[pd.DataFrame] = None, 
                        video_summary: str = "") -> Dict:
        """Hỏi đáp RAG hoàn chỉnh (tự đọc API Key từ .env hoặc UI: Gemini / Groq / OpenAI)."""
        from llm_client import call_llm, resolve_api_credentials
        retrieval_res = self.retrieve_context(question, comments_df, video_summary)
        context = retrieval_res['context_text']

        _, active_key, _ = resolve_api_credentials(self.api_key)
        if not active_key:
            return {
                'answer': (
                    "⚠️ Chưa thiết lập API Key trong `Demo/.env` hoặc ô bên trái.\n"
                    f"Dưới đây là ngữ cảnh trích xuất được từ hệ thống:\n\n{context}"
                ),
                'intent': retrieval_res['intent'],
                'context': context
            }

        prompt = (
            "Bạn là trợ lý RAG thông minh phân tích video YouTube.\n"
            "Hãy trả lời câu hỏi của người dùng CHỈ DỰA TRÊN NGỮ CẢNH ĐƯỢC CUNG CẤP DƯỚI ĐÂY.\n"
            "Nếu trong ngữ cảnh không có thông tin, hãy thành thật trả lời là không có đủ dữ liệu, không tự bịa đặt.\n"
            "Khi trích dẫn ý kiến khán giả, hãy nêu rõ số lượt like hoặc nội dung bình luận để làm bằng chứng.\n\n"
            f"--- BỐI CẢNH (CONTEXT) ---\n{context}\n\n"
            f"--- CÂU HỎI ---\n{question}\n\n"
            "--- TRẢ LỜI ---"
        )

        answer = call_llm(prompt, api_key=self.api_key, temperature=0.2, max_tokens=1024)
        return {
            'answer': answer,
            'intent': retrieval_res['intent'],
            'context': context
        }

if __name__ == '__main__':
    # Test thử nghiệm RAG
    mock_df = pd.DataFrame([
        {'text_normalized': 'video giải thích rất dễ hiểu, đồ họa đẹp mắt', 'sentiment': 1, 'like_count': 500},
        {'text_normalized': 'mic rè quá nghe nhức đầu', 'sentiment': 0, 'like_count': 120},
        {'text_normalized': 'nói lan man câu giờ', 'sentiment': 0, 'like_count': 85},
    ])
    bot = VideoRAGChatbot()
    res = bot.answer_question("Khán giả chê điều gì nhiều nhất?", mock_df, "Tóm tắt: Video nói về công nghệ pin.")
    print("Intent phát hiện:", res['intent'])
    print("\nNgữ cảnh trích xuất:\n", res['context'])
