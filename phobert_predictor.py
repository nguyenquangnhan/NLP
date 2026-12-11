import os
import re
import json
import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Dict, Optional, Callable

"""
MODULE DỰ ĐOÁN CẢM XÚC BẰNG MÔ HÌNH PHOBERT ĐÃ HUẤN LUYỆN (MODEL 1)
- Tự động tìm thư mục chứa model.safetensors trong phobert_youtube_sentiment/
- Tiền xử lý chuẩn NLP: xóa @mention, chuyển Emoji sang từ cảm xúc, chuẩn hóa Teencode, tách từ pyvi.
- Hỗ trợ dự đoán đơn lẻ và dự đoán theo lô (batch inference) để chạy nhanh trên CPU/GPU.
"""

EMOJI_MAP = {
    '❤': ' yêu thích ', '❤️': ' yêu thích ', '💖': ' yêu thích ', '💛': ' yêu thích ',
    '💕': ' yêu thích ', '💞': ' yêu thích ', '♥': ' yêu thích ', '🩷': ' yêu thích ',
    '🫶': ' yêu thích ', '<3': ' yêu thích ', '🥰': ' yêu thích ', '😍': ' yêu thích ',
    '😘': ' yêu thích ', '🤩': ' tuyệt vời ', '👍': ' tuyệt vời ', '👏': ' tuyệt vời ',
    '🎉': ' tuyệt vời ', '🔥': ' tuyệt vời ', '💯': ' tuyệt vời ', '😊': ' vui vẻ ',
    '😄': ' vui vẻ ', '😁': ' vui vẻ ', '🙏': ' cảm ơn ',
    '😡': ' tức giận ', '🤬': ' tức giận ', '😤': ' tức giận ', '👎': ' tệ ',
    '💔': ' thất vọng ', '🤮': ' kinh tởm ', '💩': ' tệ ', '🤡': ' nực cười ',
    '😒': ' chán ', '🙄': ' chán ', '🤦': ' thất vọng ', '🖕': ' tức giận ',
    '🔪': ' tức giận ', '😭': ' buồn ', '😢': ' buồn ', '😞': ' buồn ', '😔': ' buồn ',
    '😂': ' buồn cười ', '🤣': ' buồn cười ', '😆': ' buồn cười ',
}

TEENCODE_DICT = {
    'ko': 'không', 'k': 'không', 'kh': 'không', 'khg': 'không', 'hok': 'không', 'hk': 'không', 'kg': 'không',
    'đc': 'được', 'dc': 'được', 'dk': 'được', 'đk': 'được',
    'cx': 'cũng', 'cg': 'cũng',
    'j': 'gì', 'g': 'gì',
    'ng': 'người', 'ngta': 'người ta', 'mn': 'mọi người', 'mng': 'mọi người',
    'vs': 'với', 'v': 'vậy', 'z': 'vậy',
    'bt': 'bình thường', 'bth': 'bình thường',
    'ntn': 'như thế nào', 'bn': 'bao nhiêu', 'bh': 'bao giờ',
    'đag': 'đang', 'dg': 'đang', 'trc': 'trước', 'nch': 'nói chung',
    'tks': 'cảm ơn', 'thanks': 'cảm ơn', 'thank': 'cảm ơn', 'cam on': 'cảm ơn',
    'sp': 'sản phẩm', 'vid': 'video', 'cmt': 'bình luận', 'cm': 'bình luận',
    'r': 'rồi', 'òi': 'rồi', 'ròi': 'rồi',
    'ak': 'à', 'àk': 'à', 'uk': 'ừ', 'uh': 'ừ',
    'bùn': 'buồn', 'thik': 'thích', 'iu': 'yêu', 'lm': 'làm', 'nhìu': 'nhiều',
    'wa': 'quá', 'wá': 'quá', 'qá': 'quá', 'vãi': 'quá',
    't': 'tôi', 'mk': 'mình', 'mik': 'mình', 'm': 'mày', 'b': 'bạn',
    'nc': 'nói chuyện', 'chả': 'không',
    'ib': 'nhắn tin', 'rep': 'trả lời', 'sub': 'đăng ký'
}

# Chuẩn hóa Phủ định kép & Thành ngữ khen (tránh mô hình hiểu nhầm "không + chê" thành Tiêu cực)
IDIOM_MAP = [
    (r'\b(không|chẳng|chả)\s+chê\s+vào\s+đâu\s+được\b', 'rất tuyệt vời'),
    (r'\b(không|chẳng|chả)\s+thể\s+chê\b', 'rất tuyệt vời'),
    (r'\b(không|chẳng|chả)\s+có\s+gì\s+để\s+chê\b', 'rất tuyệt vời'),
    (r'\b(hết\s+chỗ\s+chê|miễn\s+chê|hết\s+chê)\b', 'rất tuyệt vời'),
    (r'\b(không|chẳng|chả)\s+(hề\s+)?(tệ|dở|chán)(\s+chút\s+nào)?\b', 'rất hay'),
    (r'\b(không|chẳng|chả)\s+(uổng\s+công|phí\s+thời\s+gian)\b', 'rất xứng đáng'),
]
_IDIOM_PATTERNS = [(re.compile(pat, flags=re.IGNORECASE), rep) for pat, rep in IDIOM_MAP]

_TEENCODE_RE = re.compile(
    r'\b(' + '|'.join(re.escape(k) for k in TEENCODE_DICT.keys()) + r')\b',
    flags=re.IGNORECASE
)

try:
    from pyvi import ViTokenizer
    HAS_PYVI = True
except ImportError:
    HAS_PYVI = False


def resolve_model_dir(base_dir: str) -> Optional[str]:
    """Tự động tìm thư mục chứa config.json (ưu tiên Demo/model/ và mọi thư mục con bên trong)."""
    model_root = os.path.join(base_dir, 'model')
    if os.path.isdir(model_root):
        if os.path.isfile(os.path.join(model_root, 'config.json')):
            return model_root
        for root, _, files in os.walk(model_root):
            if 'config.json' in files:
                return root

    candidates = [
        os.path.join(base_dir, 'phobert_youtube_sentiment_v3'),
        os.path.join(base_dir, 'phobert_youtube_sentiment', 'phobert_youtube_sentiment_v3'),
        os.path.join(base_dir, 'phobert_youtube_sentiment', 'phobert_youtube_sentiment_final'),
        os.path.join(base_dir, 'phobert_youtube_sentiment'),
        os.path.join(base_dir, 'phobert_youtube_sentiment_final'),
    ]
    for path in candidates:
        if os.path.isfile(os.path.join(path, 'config.json')):
            return path
    return None


def preprocess_for_phobert(text: str) -> str:
    """Làm sạch @mention, map Emoji, chuẩn hóa Teencode và tách từ tiếng Việt."""
    if not text or not isinstance(text, str):
        return ""
    s = text.strip()
    # Xóa @mention (cả dạng dính chữ)
    s = re.sub(r'@[A-Za-z0-9_.\-]+(?=\s|$)', ' ', s)
    s = re.sub(r'@[A-Za-z0-9_.\-]+(?=[A-ZÀ-Ỹ])', ' ', s)
    s = re.sub(r'@[^\s]+', ' ', s)
    # Chuyển Emoji sang từ cảm xúc
    for emo, word in EMOJI_MAP.items():
        if emo in s:
            s = s.replace(emo, word)
    s = re.sub(r'\b(yêu thích|tuyệt vời|tức giận|buồn cười|vui vẻ|thất vọng|buồn|tệ)(\s+\1)+\b', r'\1', s)
    # Rút gọn ký tự kéo dài (VD: "quáááá" -> "quá", "nhảmmmm" -> "nhảm")
    s = re.sub(r'([a-zA-ZÀ-ỹ])\1{2,}', r'\1', s)
    # Gom dấu câu cảm thán lặp (VD: "!!!!" -> "!")
    s = re.sub(r'([!?])\1+', r'\1', s)
    # Chuẩn hóa Teencode
    s = _TEENCODE_RE.sub(lambda m: TEENCODE_DICT[m.group(0).lower()], s)
    # Chuẩn hóa Phủ định kép & Thành ngữ khen (VD: "không chê vào đâu được" -> "rất tuyệt vời")
    for pat, rep in _IDIOM_PATTERNS:
        s = pat.sub(rep, s)
    s = re.sub(r'\s+', ' ', s).strip()
    # Tách từ tiếng Việt cho PhoBERT
    if HAS_PYVI and s:
        s = ViTokenizer.tokenize(s)
    return s


class PhoBERTSentimentPredictor:
    def __init__(self, model_path: str):
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.id2label = {0: 'Tiêu cực', 1: 'Tích cực', 2: 'Trung tính'}

        # Đọc cấu hình inference bổ sung (nếu có từ bản V3)
        self.neg_alpha = 1.0
        self.max_length = 128
        cfg_path = os.path.join(model_path, 'inference_config.json')
        if os.path.isfile(cfg_path):
            with open(cfg_path, encoding='utf-8') as f:
                cfg = json.load(f)
                self.neg_alpha = float(cfg.get('neg_alpha', 1.0))
                self.max_length = int(cfg.get('max_length', 256))

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()

    def predict_single(self, text: str) -> Dict:
        """Dự đoán cảm xúc cho 1 câu bình luận."""
        processed = preprocess_for_phobert(text)
        inputs = self.tokenizer(
            processed if processed else str(text),
            return_tensors='pt',
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=1).cpu().numpy()[0]

        if self.neg_alpha != 1.0:
            probs = probs.copy()
            probs[0] *= self.neg_alpha
            probs = probs / probs.sum()

        pred_id = int(np.argmax(probs))
        return {
            'sentiment': pred_id,
            'label': self.id2label[pred_id],
            'confidence': float(probs[pred_id]),
            'probs': {
                'Tiêu cực': float(probs[0]),
                'Tích cực': float(probs[1]),
                'Trung tính': float(probs[2]),
            },
            'processed_text': processed
        }

    def predict_batch(self, texts: List[str], batch_size: int = 32,
                      progress_callback: Optional[Callable[[float], None]] = None) -> List[Dict]:
        """Dự đoán cảm xúc hàng loạt theo lô (tối ưu tốc độ)."""
        if not texts:
            return []

        processed_texts = [preprocess_for_phobert(t) or str(t) for t in texts]
        results = []
        total = len(processed_texts)

        for start in range(0, total, batch_size):
            batch = processed_texts[start:start + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                batch_probs = F.softmax(outputs.logits, dim=1).cpu().numpy()

            for probs in batch_probs:
                if self.neg_alpha != 1.0:
                    probs = probs.copy()
                    probs[0] *= self.neg_alpha
                    probs = probs / probs.sum()
                pred_id = int(np.argmax(probs))
                results.append({
                    'sentiment': pred_id,
                    'label': self.id2label[pred_id],
                    'confidence': float(probs[pred_id]),
                })

            if progress_callback:
                progress_callback(min(1.0, (start + len(batch)) / total))

        return results
