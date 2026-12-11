import os
import requests
from typing import Optional, Tuple

"""
MODULE ĐỌC FILE .env VÀ GỌI LLM ĐA NHÀ CUNG CẤP (GEMINI / GROQ / OPENAI)
- Tự động nạp biến môi trường từ Demo/.env (không cần cài python-dotenv).
- Tự động nhận diện nhà cung cấp theo định dạng API Key:
  * gsk_...  -> Groq (Llama 3.3 70B - Miễn phí 100%, không cần thẻ!)
  * sk-...   -> OpenAI (gpt-4o-mini)
  * AIza...  -> Google Gemini (gemini-2.5-flash)
"""

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_env_file(env_path: Optional[str] = None) -> dict:
    """Đọc file .env và nạp vào os.environ (luôn cập nhật giá trị mới nhất từ .env)."""
    path = env_path or os.path.join(BASE_DIR, '.env')
    loaded = {}
    if not os.path.isfile(path):
        return loaded
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            k, v = line.split('=', 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            loaded[k] = v
            if v:
                os.environ[k] = v
    return loaded


def resolve_api_credentials(override_key: Optional[str] = None) -> Tuple[str, str, str]:
    """
    Trả về (provider, api_key, model_name).
    Ưu tiên: override_key (nếu nhập trên giao diện) -> GROQ_API_KEY / GEMINI_API_KEY / OPENAI_API_KEY trong .env.
    """
    env = load_env_file()
    key = (override_key or '').strip()

    if key:
        if key.startswith('gsk_'):
            return 'groq', key, env.get('GROQ_MODEL') or os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')
        if key.startswith('sk-'):
            return 'openai', key, env.get('OPENAI_MODEL') or os.getenv('OPENAI_MODEL', 'gpt-4o-mini')
        return 'gemini', key, env.get('GEMINI_MODEL') or os.getenv('GEMINI_MODEL', 'gemini-2.5-flash')

    # Đọc từ .env / os.environ — Ưu tiên Gemini trước (đúng kiến trúc đồ án), Groq & OpenAI dự phòng
    for prov, env_key, model_key, default_model in [
        ('gemini', 'GEMINI_API_KEY', 'GEMINI_MODEL', 'gemini-2.5-flash'),
        ('groq', 'GROQ_API_KEY', 'GROQ_MODEL', 'openai/gpt-oss-120b'),
        ('openai', 'OPENAI_API_KEY', 'OPENAI_MODEL', 'gpt-4o-mini'),
    ]:
        val = (env.get(env_key) or os.getenv(env_key, '')).strip()
        if val:
            mdl = (env.get(model_key) or os.getenv(model_key, default_model)).strip() or default_model
            return prov, val, mdl

    return '', '', ''


def _invoke_provider(provider: str, key: str, model: str, prompt: str,
                     temperature: float, max_tokens: int) -> Tuple[bool, str]:
    """Gọi 1 nhà cung cấp cụ thể, trả về (success, text_or_error)."""
    try:
        if provider == 'groq':
            res = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60
            )
            if res.status_code == 200:
                return True, res.json()['choices'][0]['message']['content']
            return False, f"❌ Lỗi Groq API (Status {res.status_code}): {res.text[:300]}"

        if provider == 'openai':
            res = requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                },
                timeout=60
            )
            if res.status_code == 200:
                return True, res.json()['choices'][0]['message']['content']
            return False, f"❌ Lỗi OpenAI API (Status {res.status_code}): {res.text[:300]}"

        endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        res = requests.post(
            endpoint,
            headers={"Content-Type": "application/json"},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens}
            },
            timeout=60
        )
        if res.status_code == 200:
            return True, res.json()['candidates'][0]['content']['parts'][0]['text']
        return False, f"❌ Lỗi Gemini API (Status {res.status_code}): {res.text[:350]}"
    except Exception as e:
        return False, f"❌ Lỗi kết nối LLM API: {str(e)}"


def call_llm(prompt: str, api_key: Optional[str] = None,
             temperature: float = 0.3, max_tokens: int = 2048) -> str:
    """Gọi LLM thống nhất: ưu tiên Gemini 2.5 Flash, tự động dự phòng sang Groq nếu gặp lỗi/quá tải."""
    provider, key, model = resolve_api_credentials(api_key)
    if not key:
        return (
            "⚠️ Chưa có API Key! Hãy dán key vào file `Demo/.env` (hỗ trợ `GEMINI_API_KEY`, `GROQ_API_KEY`, hoặc `OPENAI_API_KEY`) "
            "hoặc nhập vào ô bên trái giao diện."
        )

    ok, result = _invoke_provider(provider, key, model, prompt, temperature, max_tokens)
    if ok:
        return result

    # Tự động fallback sang nhà cung cấp dự phòng trong .env nếu nhà cung cấp chính lỗi (429/403/timeout)
    if not (api_key or '').strip():
        env = load_env_file()
        fallbacks = [
            ('groq', env.get('GROQ_API_KEY', ''), env.get('GROQ_MODEL', 'openai/gpt-oss-120b') or 'openai/gpt-oss-120b'),
            ('gemini', env.get('GEMINI_API_KEY', ''), env.get('GEMINI_MODEL', 'gemini-2.5-flash') or 'gemini-2.5-flash'),
            ('openai', env.get('OPENAI_API_KEY', ''), env.get('OPENAI_MODEL', 'gpt-4o-mini') or 'gpt-4o-mini'),
        ]
        for fb_prov, fb_key, fb_mdl in fallbacks:
            if fb_prov != provider and fb_key:
                ok2, res2 = _invoke_provider(fb_prov, fb_key, fb_mdl, prompt, temperature, max_tokens)
                if ok2:
                    return res2

    return result
