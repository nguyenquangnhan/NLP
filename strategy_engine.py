import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Dict, List, Optional
import os
import requests

"""
MODULE GỢI Ý CHIẾN LƯỢC VIDEO TIẾP THEO (STRATEGY ENGINE - MODULE 4)
Cơ chế:
1. Trích xuất Top khía cạnh bị chê nhiều nhất từ tập comment NEGATIVE (dùng TF-IDF N-grams).
2. Trích xuất Top khía cạnh được khen nhiều nhất từ tập comment POSITIVE.
3. Kết hợp với nội dung chính của video (Summary) để sinh bản khuyến nghị hành động cụ thể cho YouTuber.
"""

VIETNAMESE_STOPWORDS = {
    'là', 'của', 'và', 'có', 'thì', 'mà', 'nhưng', 'được', 'cho', 'với', 'trong', 'đã',
    'đang', 'sẽ', 'ở', 'tại', 'ra', 'vào', 'lại', 'lên', 'xuống', 'này', 'đó', 'kia',
    'một', 'các', 'những', 'nhiều', 'rất', 'quá', 'lắm', 'khi', 'nếu', 'để', 'vì', 'do',
    'bởi', 'như', 'vậy', 'thế', 'ai', 'gì', 'sao', 'nào', 'đâu', 'cũng', 'chỉ', 'người',
    'video', 'clip', 'xem', 'kênh', 'ad', 'admin', 'bạn', 'mình', 'em', 'anh', 'chị'
}

class ContentStrategyEngine:
    LABEL_DISPLAY = {
        'production_quality': '🔊🎥 Cải thiện kỹ thuật sản xuất (Âm thanh / Hình ảnh / Nhịp độ)',
        'ads_objectivity': '🛡️ Giảm quảng cáo / Tăng tính khách quan',
        'depth_factcheck': '📚 Kiểm chứng & Nâng cao chiều sâu nội dung',
        'strengths_part2': '🚀 Phát huy thế mạnh & Làm tiếp Phần 2',
    }

    def __init__(self, top_n_keywords: int = 5, model_path: Optional[str] = None):
        self.top_n = top_n_keywords
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.model_path = model_path or os.path.join(base_dir, 'model', 'strategy_model.joblib')
        self.bundle = None
        if os.path.isfile(self.model_path):
            try:
                import joblib
                self.bundle = joblib.load(self.model_path)
            except Exception:
                self.bundle = None

    def predict_strategy_labels(self, comments_df: pd.DataFrame, content_text: str = "", score_res: Optional[Dict] = None, video_meta: Optional[Dict] = None) -> List[Dict]:
        """Dự đoán xác suất đa nhãn bằng Model 4 tự huấn luyện (tương thích cả V1 và V2)."""
        if not self.bundle or comments_df is None or len(comments_df) == 0:
            return []

        n_c = len(comments_df)
        is_pos = comments_df['sentiment'] == 1
        is_neg = comments_df['sentiment'] == 0
        is_neu = comments_df['sentiment'] == 2

        pos_pct = float(is_pos.mean())
        neg_pct = float(is_neg.mean())
        neu_pct = float(is_neu.mean())
        s_video = float(score_res.get('s_video', pos_pct - neg_pct)) if score_res else float(pos_pct - neg_pct)

        likes = pd.to_numeric(comments_df['like_count'], errors='coerce').fillna(0.0).clip(lower=0.0) if 'like_count' in comments_df.columns else pd.Series(0.0, index=comments_df.index)
        avg_likes = float(likes.mean())
        total_likes = float(likes.sum())
        neg_like_share = float(likes[is_neg].sum() / total_likes) if total_likes > 0 else 0.0
        pos_like_share = float(likes[is_pos].sum() / total_likes) if total_likes > 0 else 0.0

        texts_series = comments_df['text_normalized'].fillna('').astype(str)
        avg_words = float(texts_series.str.split().str.len().mean())
        question_rate = float(texts_series.str.contains(r'\?|\b(?:sao|bao nhiêu|thế nào|có không|ở đâu|phần 2|p2)\b', case=False, regex=True).mean())
        reply_rate = float(comments_df['parent_id'].notna().mean()) if 'parent_id' in comments_df.columns else 0.0
        emoji_rate = float(comments_df['has_emoji'].fillna(False).astype(bool).mean()) if 'has_emoji' in comments_df.columns else 0.0
        teencode_rate = float(comments_df['has_teencode'].fillna(False).astype(bool).mean()) if 'has_teencode' in comments_df.columns else 0.0

        if 'text_segmented' in comments_df.columns:
            seg_series = comments_df['text_segmented'].fillna(texts_series).astype(str)
        else:
            try:
                from pyvi import ViTokenizer
                seg_series = texts_series.apply(lambda t: ViTokenizer.tokenize(t) if t.strip() else '')
            except Exception:
                seg_series = texts_series

        comments_text = ' '.join(seg_series.tolist())
        neg_comments_text = ' '.join(seg_series[is_neg].tolist())
        pos_comments_text = ' '.join(seg_series[is_pos].tolist())

        meta = video_meta or {}
        row_df = pd.DataFrame([{
            'content_text': str(content_text or ''),
            'comments_text': comments_text,
            'neg_comments_text': neg_comments_text,
            'pos_comments_text': pos_comments_text,
            'pos_pct': pos_pct,
            'neg_pct': neg_pct,
            'neu_pct': neu_pct,
            's_video': s_video,
            'log_n_comments': float(np.log1p(n_c)),
            'avg_likes': avg_likes,
            'neg_like_share': neg_like_share,
            'pos_like_share': pos_like_share,
            'avg_words': avg_words,
            'emoji_rate': emoji_rate,
            'teencode_rate': teencode_rate,
            'reply_rate': reply_rate,
            'question_rate': question_rate,
            'n_chapters': float(meta.get('n_chapters', 0.0) or 0.0),
            'n_comment_timestamps': float(meta.get('n_comment_timestamps', 0.0) or 0.0),
            'like_rate': float(meta.get('like_rate', 0.0) or 0.0),
            'comment_rate': float(meta.get('comment_rate', 0.0) or 0.0),
            'log_views': float(meta.get('log_views', 0.0) or 0.0),
            'age_days': float(meta.get('age_days', 0.0) or 0.0),
            'log_subscribers': float(meta.get('log_subscribers', 0.0) or 0.0),
        }])

        pipe = self.bundle['pipe']
        labels = self.bundle['labels']
        thresholds = self.bundle['thresholds']
        probs = pipe.predict_proba(row_df)[0]

        preds = []
        for lbl, p, th in zip(labels, probs, thresholds):
            preds.append({
                'label_key': lbl,
                'label_name': self.LABEL_DISPLAY.get(lbl, lbl),
                'probability': round(float(p) * 100, 1),
                'threshold_pct': round(float(th) * 100, 1),
                'recommended': bool(p >= th),
            })
        preds.sort(key=lambda x: x['probability'], reverse=True)
        return preds

    def extract_key_topics(self, texts: List[str], max_features: int = 5) -> List[Dict]:
        """Trích xuất cụm từ khóa nổi bật (N-grams) bằng TF-IDF."""
        clean_texts = [str(t).strip() for t in texts if pd.notna(t) and len(str(t).strip()) > 5]
        if len(clean_texts) < 2:
            return []

        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(2, 3), # Lấy cụm 2 đến 3 từ (ví dụ: 'âm thanh rè', 'quảng cáo nhiều')
                stop_words=list(VIETNAMESE_STOPWORDS),
                max_features=max_features * 3,
                min_df=1
            )
            tfidf_matrix = vectorizer.fit_transform(clean_texts)
            feature_names = vectorizer.get_feature_names_out()
            scores = np.asarray(tfidf_matrix.sum(axis=0)).ravel()
            
            top_indices = scores.argsort()[::-1][:max_features]
            results = []
            for idx in top_indices:
                results.append({
                    'phrase': feature_names[idx],
                    'importance_score': round(float(scores[idx]), 3)
                })
            return results
        except Exception:
            return []

    def generate_recommendations(self, 
                                 comments_df: pd.DataFrame, 
                                 video_summary: str = "", 
                                 api_key: Optional[str] = None,
                                 content_text: str = "",
                                 score_res: Optional[Dict] = None) -> Dict:
        """
        Nhận DataFrame bình luận đã có sentiment (0: NEG, 1: POS, 2: NEU)
        và trả về kết quả từ Model 4 tự train + phân tích khía cạnh + gợi ý kịch bản.
        """
        ml_predictions = self.predict_strategy_labels(comments_df, content_text=content_text, score_res=score_res)
        chosen_actions = [p['label_name'] for p in ml_predictions if p['recommended']]
        neg_comments = comments_df[comments_df['sentiment'] == 0]['text_normalized'].tolist()
        pos_comments = comments_df[comments_df['sentiment'] == 1]['text_normalized'].tolist()

        top_neg_topics = self.extract_key_topics(neg_comments, max_features=self.top_n)
        top_pos_topics = self.extract_key_topics(pos_comments, max_features=self.top_n)

        neg_phrases = [item['phrase'] for item in top_neg_topics]
        pos_phrases = [item['phrase'] for item in top_pos_topics]

        # Sinh gợi ý thông minh dựa trên cụm chủ đề
        actionable_advice = []
        
        # Kiểm tra các khía cạnh kỹ thuật hay bị chê
        neg_str = " ".join(neg_phrases).lower()
        if any(w in neg_str for w in ['âm thanh', 'mic', 'nhạc', 'tiếng']):
            actionable_advice.append("🔊 Cải thiện âm thanh: Kiểm tra lại cân bằng giữa nhạc nền và giọng nói, khử rè mic.")
        if any(w in neg_str for w in ['dài dòng', 'lan man', 'buồn ngủ', 'câu giờ']):
            actionable_advice.append("✂️ Tối ưu nhịp độ: Cắt giảm phần mở đầu dài dòng, đi thẳng vào trọng tâm nhanh hơn.")
        if any(w in neg_str for w in ['quảng cáo', 'tài trợ']):
            actionable_advice.append("⏳ Phân bổ tài trợ: Giảm thời lượng quảng cáo hoặc gắn timestamp rõ ràng để khán giả không khó chịu.")
        if any(w in neg_str for w in ['mờ', 'chất lượng', 'rung', 'hình']):
            actionable_advice.append("🎥 Nâng cấp hình ảnh: Tăng độ nét xuất video và ổn định khung hình.")

        if not actionable_advice:
            actionable_advice.append("✨ Giữ vững phong cách: Tiếp tục phát huy các nội dung được khen ngợi và duy trì tương tác tốt với khán giả.")

        # Gọi LLM (Gemini / Groq / OpenAI đọc từ .env hoặc UI) để tạo bản kịch bản video tiếp theo chi tiết hơn
        llm_suggestion = ""
        from llm_client import call_llm, resolve_api_credentials
        _, active_key, _ = resolve_api_credentials(api_key)
        if active_key and video_summary:
            prompt = (
                "Bạn là cố vấn chiến lược nội dung YouTube chuyên nghiệp.\n"
                f"Video vừa rồi có nội dung: {video_summary[:500]}...\n"
                f"- Các nhóm hành động Model 4 (Multi-Label Classifier) đã dự đoán cần ưu tiên: {', '.join(chosen_actions) if chosen_actions else 'Duy trì phong độ hiện tại'}\n"
                f"- Khán giả khen nhiều nhất về: {', '.join(pos_phrases) if pos_phrases else 'Nội dung chung'}\n"
                f"- Khán giả phàn nàn/chê nhiều nhất về: {', '.join(neg_phrases) if neg_phrases else 'Không có phàn nàn lớn'}\n\n"
                "Hãy đưa ra 3 đề xuất ngắn gọn cho video tiếp theo:\n"
                "1. Điểm cần sửa ngay (Action item)\n"
                "2. Chủ đề kịch bản phần 2 gợi ý cho khán giả đang tò mò\n"
                "3. Lời khuyên tối ưu tương tác."
            )
            llm_suggestion = call_llm(prompt, api_key=api_key, temperature=0.4, max_tokens=1024)

        return {
            'ml_strategy_predictions': ml_predictions,
            'model4_loaded': self.bundle is not None,
            'top_praised_aspects': top_pos_topics,
            'top_criticized_aspects': top_neg_topics,
            'rule_based_recommendations': actionable_advice,
            'llm_strategic_suggestions': llm_suggestion
        }

if __name__ == '__main__':
    # Test thử nghiệm
    mock_df = pd.DataFrame([
        {'text_normalized': 'video giải thích rất dễ hiểu, đồ họa đẹp mắt', 'sentiment': 1},
        {'text_normalized': 'rất thích cách bạn chia sẻ, đồ họa đẹp mắt', 'sentiment': 1},
        {'text_normalized': 'mic rè quá nghe nhức đầu, âm thanh tệ', 'sentiment': 0},
        {'text_normalized': 'nói dài dòng buồn ngủ, âm thanh rè quá', 'sentiment': 0},
    ])
    engine = ContentStrategyEngine()
    rec = engine.generate_recommendations(mock_df)
    print("=== KẾT QUẢ PHÂN TÍCH CHIẾN LƯỢC ===")
    print("Điểm được khen:", rec['top_praised_aspects'])
    print("Điểm bị chê   :", rec['top_criticized_aspects'])
    print("Khuyến nghị   :", rec['rule_based_recommendations'])
