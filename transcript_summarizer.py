import os
import re
import json
import requests
from typing import Dict, List, Optional, Tuple

"""
MODULE KÉO PHỤ ĐỀ (TRANSCRIPT) VÀ TÓM TẮT VIDEO YOUTUBE BẰNG GEMINI API
- Hỗ trợ đầy đủ youtube-transcript-api phiên bản mới (v1.x: .fetch() / .list()) lẫn bản cũ (v0.6: .get_transcript()).
- Hỗ trợ fallback tóm tắt từ Tiêu đề + Mô tả + Bình luận nếu video tắt phụ đề hoặc IP cloud bị YouTube giới hạn.
"""

def extract_video_id(url_or_id: str) -> str:
    """Trích xuất 11 ký tự Video ID từ link YouTube bất kỳ."""
    url = url_or_id.strip()
    pattern = r'(?:v=|\/|be\/|shorts\/)([0-9A-Za-z_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else url


def _normalize_snippets(raw_items) -> List[Dict]:
    """Chuẩn hóa cả FetchedTranscriptSnippet (v1.x) lẫn dict (v0.6) về list[dict]."""
    normalized = []
    if hasattr(raw_items, 'to_raw_data'):
        return raw_items.to_raw_data()
    for item in raw_items:
        if isinstance(item, dict):
            normalized.append({
                'text': item.get('text', ''),
                'start': item.get('start', 0),
                'duration': item.get('duration', 0),
            })
        else:
            normalized.append({
                'text': getattr(item, 'text', ''),
                'start': getattr(item, 'start', 0),
                'duration': getattr(item, 'duration', 0),
            })
    return normalized


def fetch_youtube_transcript(video_id: str, languages: List[str] = ['vi', 'en']) -> Tuple[List[Dict], str]:
    """
    Lấy phụ đề từ YouTube theo video_id.
    Trả về (transcript_list, error_message).
    """
    clean_id = extract_video_id(video_id)
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return [], "Chưa cài thư viện 'youtube-transcript-api' (pip install youtube-transcript-api)."

    try:
        # Phiên bản mới youtube-transcript-api >= 1.0 (dùng instance .fetch / .list)
        if hasattr(YouTubeTranscriptApi, 'fetch'):
            ytt_api = YouTubeTranscriptApi()
            try:
                fetched = ytt_api.fetch(clean_id, languages=languages)
                return _normalize_snippets(fetched), ""
            except Exception:
                # Thử liệt kê toàn bộ phụ đề sẵn có (kể cả auto-generated) rồi lấy bản đầu tiên
                tlist = ytt_api.list(clean_id)
                for tr in tlist:
                    try:
                        fetched = tr.fetch()
                        return _normalize_snippets(fetched), ""
                    except Exception:
                        continue
                return [], "Video này không có phụ đề công khai."
        else:
            # Phiên bản cũ youtube-transcript-api v0.6
            fetched = YouTubeTranscriptApi.get_transcript(clean_id, languages=languages)
            return _normalize_snippets(fetched), ""
    except Exception as e:
        err = str(e)
        if "IpBlocked" in err or "RequestBlocked" in err or "blocked" in err.lower():
            return [], "YouTube đang tạm chặn IP máy chủ cloud (Google Colab) khi kéo phụ đề tự động."
        if "TranscriptsDisabled" in err or "NoTranscriptFound" in err:
            return [], "Video này đã tắt phụ đề hoặc không có phụ đề tiếng Việt/Anh."
        return [], f"Không lấy được phụ đề ({err[:160]})."


def format_transcript_with_timestamps(transcript: List[Dict]) -> str:
    """Chuyển phụ đề dạng danh sách thành văn bản có mốc thời gian [MM:SS]."""
    if not transcript:
        return ""
    lines = []
    for item in transcript:
        start_sec = int(float(item.get('start', 0)))
        minutes = start_sec // 60
        seconds = start_sec % 60
        time_str = f"[{minutes:02d}:{seconds:02d}]"
        text = str(item.get('text', '')).replace('\n', ' ').strip()
        if text:
            lines.append(f"{time_str} {text}")
    return "\n".join(lines)


def summarize_with_gemini(transcript_text: str, api_key: Optional[str] = None, model: str = "gemini-2.5-flash") -> str:
    """Gọi LLM (Gemini / Groq / OpenAI đọc từ .env hoặc UI) để tóm tắt transcript thành 2 phần."""
    from llm_client import call_llm
    safe_text = transcript_text[:40000]
    prompt = (
        "Bạn là chuyên gia phân tích và tóm tắt video YouTube tiếng Việt.\n"
        "Dưới đây là phụ đề (transcript) của video kèm mốc thời gian [MM:SS].\n"
        "Hãy đọc kỹ và tạo bản tóm tắt gồm 2 phần có cấu trúc rõ ràng sau:\n\n"
        "## PHẦN 1: Ý CHÍNH TOÀN VIDEO\n"
        "- Tóm tắt 3-5 gạch đầu dòng cô đọng nhất về thông điệp, luận điểm chính và giá trị cốt lõi của video.\n\n"
        "## PHẦN 2: CÁC MỐC THỜI GIAN QUAN TRỌNG\n"
        "- Trình bày danh sách các mốc thời gian [MM:SS] kèm nội dung tóm tắt ngắn cho từng phần.\n\n"
        "--- PHỤ ĐỀ VIDEO ---\n"
        f"{safe_text}"
    )
    return call_llm(prompt, api_key=api_key, temperature=0.4, max_tokens=2048)


def summarize_fallback_metadata(title: str, description: str, top_comments: List[str],
                                api_key: Optional[str] = None, model: str = "gemini-2.5-flash") -> str:
    """Fallback: Tóm tắt nội dung video từ Tiêu đề + Mô tả + Bình luận khi không kéo được phụ đề."""
    from llm_client import call_llm, resolve_api_credentials
    _, key, _ = resolve_api_credentials(api_key)
    if not key:
        return ""
    cmt_block = "\n".join(f"- {c}" for c in top_comments[:10])
    prompt = (
        "Video YouTube này không có phụ đề tự động. Hãy dựa vào Tiêu đề, Mô tả và các bình luận tiêu biểu dưới đây "
        "để tóm tắt ngắn gọn (3-5 gạch đầu dòng) nội dung chính và chủ đề thảo luận của video bằng tiếng Việt:\n\n"
        f"- Tiêu đề: {title}\n"
        f"- Mô tả: {str(description)[:2000]}\n"
        f"- Một số bình luận khán giả:\n{cmt_block}"
    )
    return call_llm(prompt, api_key=api_key, temperature=0.4, max_tokens=1024)


def process_video_summary(url_or_id: str, api_key: Optional[str] = None,
                          fallback_title: str = "", fallback_desc: str = "",
                          fallback_comments: Optional[List[str]] = None) -> Dict:
    """Quy trình trọn gói: Nhận URL/ID -> Kéo Transcript -> Tóm tắt bằng Gemini (kèm fallback)."""
    video_id = extract_video_id(url_or_id)
    transcript, err_msg = fetch_youtube_transcript(video_id)

    if transcript:
        formatted_transcript = format_transcript_with_timestamps(transcript)
        summary = summarize_with_gemini(formatted_transcript, api_key=api_key)
        return {
            'video_id': video_id,
            'has_transcript': True,
            'transcript_lines_count': len(transcript),
            'formatted_transcript': formatted_transcript,
            'summary': summary,
            'error_reason': ''
        }

    # Fallback: thử tóm tắt bằng Metadata + Comments nếu có Gemini key
    fb_summary = ""
    if api_key and (fallback_title or fallback_desc):
        fb_summary = summarize_fallback_metadata(
            fallback_title, fallback_desc, fallback_comments or [], api_key=api_key
        )

    return {
        'video_id': video_id,
        'has_transcript': False,
        'transcript_lines_count': 0,
        'formatted_transcript': '',
        'summary': fb_summary if fb_summary else f"Không lấy được phụ đề tự động. Lý do: {err_msg}",
        'is_fallback_summary': bool(fb_summary),
        'error_reason': err_msg
    }
