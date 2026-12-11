import math
import numpy as np
import pandas as pd

"""
MODULE TÍNH ĐIỂM CẢM XÚC VÀ PHÁN ĐOÁN VIDEO YOUTUBE (S_video)
Công thức:
    w_k = log(1 + like_count_k) + 1
    S_video = ( sum_{i in POS} w_i * C_i - sum_{j in NEG} w_j * C_j ) / sum_{k in ALL} w_k

Ngưỡng kết luận (Verdict):
    S_video > tau (mặc định +0.15)  -> TÍCH CỰC (Positive)
    S_video < -tau (mặc định -0.15) -> TIÊU CỰC (Negative)
    Còn lại                        -> TRANH CÃI / TRUNG LẬP (Mixed / Neutral)
"""

class VideoSentimentScorer:
    def __init__(self, tau: float = 0.15):
        self.tau = tau

    def compute_weight(self, like_count: int) -> float:
        """Tính trọng số theo số lượt like (giảm độ lệch quá lớn bằng log)."""
        likes = max(0, int(like_count)) if pd.notna(like_count) else 0
        return math.log(1 + likes) + 1.0

    def calculate_score(self, comments_df: pd.DataFrame, 
                        sentiment_col: str = 'sentiment', 
                        confidence_col: str = 'confidence', 
                        like_col: str = 'like_count') -> dict:
        """
        Nhận DataFrame bình luận của 1 video và tính toán chỉ số S_video.
        sentiment: 0 (Tiêu cực), 1 (Tích cực), 2 (Trung tính)
        """
        if comments_df is None or len(comments_df) == 0:
            return {
                'total_comments': 0,
                's_video': 0.0,
                'verdict': 'CHƯA ĐỦ DỮ LIỆU',
                'explanation': 'Video không có bình luận nào.'
            }

        df = comments_df.copy()
        
        # Đảm bảo các cột cần thiết có giá trị mặc định
        if confidence_col not in df.columns:
            df[confidence_col] = 1.0 # Mặc định độ tin cậy là 1.0 nếu chưa có
        if like_col not in df.columns:
            df[like_col] = 0

        # Tính trọng số w_k cho từng bình luận
        df['weight'] = df[like_col].apply(self.compute_weight)
        df['weighted_score'] = df['weight'] * df[confidence_col]

        # Tách các tập POS, NEG, NEU
        pos_df = df[df[sentiment_col] == 1]
        neg_df = df[df[sentiment_col] == 0]
        neu_df = df[df[sentiment_col] == 2]

        sum_pos = pos_df['weighted_score'].sum()
        sum_neg = neg_df['weighted_score'].sum()
        sum_total_weight = df['weight'].sum()

        # Tính chỉ số S_video
        s_video = (sum_pos - sum_neg) / sum_total_weight if sum_total_weight > 0 else 0.0
        s_video = round(float(s_video), 4)

        # Phán đoán (Verdict)
        if s_video > self.tau:
            verdict = "TÍCH CỰC (Positive)"
            color = "green"
            icon = "👍"
        elif s_video < -self.tau:
            verdict = "TIÊU CỰC (Negative)"
            color = "red"
            icon = "👎"
        else:
            verdict = "TRANH CÃI / TRUNG LẬP (Mixed / Neutral)"
            color = "orange"
            icon = "⚖️"

        # Tỷ lệ % cảm xúc
        n_total = len(df)
        pct_pos = round(len(pos_df) / n_total * 100, 2)
        pct_neg = round(len(neg_df) / n_total * 100, 2)
        pct_neu = round(len(neu_df) / n_total * 100, 2)

        # Trích xuất Top bình luận có sức ảnh hưởng lớn nhất (nhiều like & tự tin cao)
        top_pos = pos_df.sort_values(by='weighted_score', ascending=False).head(3)
        top_neg = neg_df.sort_values(by='weighted_score', ascending=False).head(3)

        return {
            'total_comments': n_total,
            'total_likes': int(df[like_col].sum()),
            's_video': s_video,
            'verdict': verdict,
            'icon': icon,
            'color': color,
            'distribution': {
                'positive_pct': pct_pos,
                'negative_pct': pct_neg,
                'neutral_pct': pct_neu,
                'positive_count': len(pos_df),
                'negative_count': len(neg_df),
                'neutral_count': len(neu_df)
            },
            'top_positive_comments': top_pos[['text_normalized', 'like_count']].to_dict('records') if 'text_normalized' in df.columns else [],
            'top_negative_comments': top_neg[['text_normalized', 'like_count']].to_dict('records') if 'text_normalized' in df.columns else []
        }

if __name__ == '__main__':
    # Test thử nghiệm với dữ liệu giả lập
    sample_data = pd.DataFrame([
        {'text_normalized': 'Video rất hay và ý nghĩa!', 'sentiment': 1, 'confidence': 0.95, 'like_count': 1200},
        {'text_normalized': 'Cảm ơn ad, đồ họa đẹp mắt.', 'sentiment': 1, 'confidence': 0.90, 'like_count': 300},
        {'text_normalized': 'Mic rè quá nghe nhức đầu.', 'sentiment': 0, 'confidence': 0.88, 'like_count': 50},
        {'text_normalized': 'Bài nhạc đoạn 02:15 là gì vậy?', 'sentiment': 2, 'confidence': 0.80, 'like_count': 10},
    ])
    
    scorer = VideoSentimentScorer(tau=0.15)
    result = scorer.calculate_score(sample_data)
    
    print("="*50)
    print(" KẾT QUẢ PHÁN ĐOÁN VIDEO THỬ NGHIỆM")
    print("="*50)
    print(f"Chỉ số S_video : {result['s_video']}")
    print(f"Kết luận       : {result['icon']} {result['verdict']}")
    print(f"Tỷ lệ cảm xúc  : Tích cực {result['distribution']['positive_pct']}% | Tiêu cực {result['distribution']['negative_pct']}% | Trung tính {result['distribution']['neutral_pct']}%")
    print("="*50)
