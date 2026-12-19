import re
import time
import os
from typing import TYPE_CHECKING
from dotenv import load_dotenv
if TYPE_CHECKING:
    from avatars.base_avatar import BaseAvatar
from utils.logger import logger

load_dotenv()

# Fixed built-in action tags the LLM can emit at the start of a reply, mapped to
# audiotype IDs in data/custom_config.json (2: nod, 3: waving, 4: explain).
ACTION_TAGS = {
    "NOD": 2,
    "WAVE": 3,
    "WAVING": 3,
    "EXPLAIN": 4,
}
_ACTION_TAG_RE = re.compile(r"^\s*[-*]*\s*\[([A-Za-z0-9_]+)\]\s*:?\s*")
_ANY_ACTION_TAG_RE = re.compile(r"\[(?:NOD|WAVE|WAVING|EXPLAIN|NONE)\]\s*", re.IGNORECASE)

_FIXED_TAG_DESCRIPTIONS = [
    ("WAVE", "for greetings or goodbyes"),
    ("NOD", "for agreeing, confirming, or praising"),
    ("EXPLAIN", "for explaining, introducing products, or giving detailed answers"),
]


def _build_action_context(avatar_id: str = ""):
    """Build (system_prompt, tag_to_audiotype, strip_regex) combining fixed and per-avatar DB actions."""
    tag_map = dict(ACTION_TAGS)
    desc_map = {tag: desc for tag, desc in _FIXED_TAG_DESCRIPTIONS}
    custom_order = []

    if avatar_id:
        try:
            from server import admin_db
            for act in admin_db.list_avatar_actions(avatar_id):
                tag = (act.get("tag") or "").strip().upper()
                if not tag or tag == "NONE":
                    continue
                tag_map[tag] = int(act["audiotype"])
                desc = (act.get("description") or "").strip()
                if tag in desc_map:
                    if desc:
                        desc_map[tag] = desc
                else:
                    desc_map[tag] = desc or f"custom {tag.lower()} gesture"
                    custom_order.append(tag)
        except Exception:
            pass

    lines = [
        "You are a helpful Vietnamese-speaking digital human assistant. "
        "Reply concisely and conversationally in the user's language (never mix Chinese characters into Vietnamese).",
        "ALWAYS start your reply with exactly one bracketed action tag followed by a space:",
    ]
    for tag, _ in _FIXED_TAG_DESCRIPTIONS:
        lines.append(f"[{tag}] {desc_map[tag]}")
    for tag in custom_order:
        lines.append(f"[{tag}] {desc_map[tag]}")
    lines.append("[NONE] for short trivial facts or math with no gesture")

    few_shot = [
        {"role": "user", "content": "Xin chào"},
        {"role": "assistant", "content": "[WAVE] Xin chào bạn! Tôi có thể giúp gì cho bạn?"},
        {"role": "user", "content": "Áo này đẹp quá đúng không?"},
        {"role": "assistant", "content": "[NOD] Đúng rồi, mẫu áo này rất đẹp và dễ phối đồ."},
        {"role": "user", "content": "Giới thiệu về sản phẩm này giúp tôi"},
        {"role": "assistant", "content": "[EXPLAIN] Sản phẩm này làm từ chất liệu cotton cao cấp, thoáng mát và rất bền màu."},
        {"role": "user", "content": "1 + 1 bằng mấy?"},
        {"role": "assistant", "content": "[NONE] 1 cộng 1 bằng 2."},
    ]

    all_tags = sorted(set(tag_map.keys()) | {"NONE"}, key=len, reverse=True)
    strip_re = re.compile(r"\[(?:" + "|".join(re.escape(t) for t in all_tags) + r")\]\s*:?\s*", re.IGNORECASE)
    return "\n".join(lines), few_shot, tag_map, strip_re

# Built-in LLM providers. Each exposes an OpenAI-compatible chat completions
# endpoint; the active one is selected with --llm_provider (default: dashscope).
LLM_PROVIDERS = {
    "dashscope": {
        "api_key_env": "DASHSCOPE_API_KEY",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "default_model": "qwen-plus",
    },
    "orcarouter": {
        "api_key_env": "ORCAROUTER_API_KEY",
        "base_url": "https://api.orcarouter.ai/v1",
        "default_model": "orcarouter/auto",
    },
    "ollama": {
        "api_key_env": "OLLAMA_API_KEY",
        "default_api_key": "ollama",
        "base_url_env": "OLLAMA_BASE_URL",
        "base_url": "http://localhost:11434/v1",
        "default_model": "qwen2.5:3b",
    },
}


def _llm_provider(opt) -> str:
    """Return the configured provider name (CLI/YAML > .env LLM_PROVIDER > dashscope)."""
    return getattr(opt, 'llm_provider', '') or os.getenv('LLM_PROVIDER', '') or 'dashscope'


def _llm_client(opt):
    """Create the OpenAI-compatible client for the configured provider."""
    from openai import OpenAI
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    api_key = (
        os.getenv('LLM_API_KEY')
        or os.getenv(cfg['api_key_env'])
        or cfg.get('default_api_key')
    )
    base_url = (
        os.getenv('LLM_BASE_URL')
        or (os.getenv(cfg['base_url_env']) if cfg.get('base_url_env') else None)
        or cfg['base_url']
    )
    return OpenAI(
        api_key=api_key,
        base_url=base_url,
    )


def _llm_model(opt) -> str:
    """Resolve the model name (CLI/YAML > .env LLM_MODEL > provider default)."""
    cfg = LLM_PROVIDERS.get(_llm_provider(opt), LLM_PROVIDERS['dashscope'])
    return getattr(opt, 'llm_model', '') or os.getenv('LLM_MODEL', '') or cfg['default_model']


def llm_response(message,avatar_session:'BaseAvatar',datainfo:dict={}):
    try:
        opt = avatar_session.opt
        start = time.perf_counter()
        client = _llm_client(opt)
        model = _llm_model(opt)
        end = time.perf_counter()
        logger.info(f"llm Time init: {end-start}s,{message}")
        avatar_id = getattr(opt, 'avatar_id', '')
        system_prompt, few_shot, tag_map, strip_tag_re = _build_action_context(avatar_id)
        completion = client.chat.completions.create(
            model=model,
            messages=[{'role': 'system', 'content': system_prompt}]
                     + few_shot
                     + [{'role': 'user', 'content': message}],
            temperature=0.3,
            stream=True,
            # Display token usage in the last line of the streamed response.
            stream_options={"include_usage": True}
        )
        result=""
        first = True
        tag_resolved = False
        prefix_buf = ""

        def _flush_text(chunk_text: str):
            nonlocal result
            clean = strip_tag_re.sub("", chunk_text)
            if not clean:
                return
            lastpos = 0
            for i, char in enumerate(clean):
                if char in ",.!;:，。！？：；":
                    result = result + clean[lastpos:i+1]
                    lastpos = i + 1
                    if len(result) > 10:
                        out = result.strip()
                        if out:
                            logger.info(out)
                            avatar_session.put_msg_txt(out, datainfo)
                        result = ""
            result = result + clean[lastpos:]

        for chunk in completion:
            if len(chunk.choices)>0:
                #print(chunk.choices[0].delta.content)
                if first:
                    end = time.perf_counter()
                    logger.info(f"llm Time to first chunk: {end-start}s")
                    first = False
                msg = chunk.choices[0].delta.content
                if msg is None:
                    continue
                if not tag_resolved:
                    prefix_buf += msg
                    stripped = prefix_buf.lstrip()
                    if not stripped:
                        continue
                    if stripped.startswith(("[", "-", "*")):
                        if "]" in stripped:
                            m = _ACTION_TAG_RE.match(prefix_buf)
                            if m:
                                tag = m.group(1).upper()
                                audiotype = tag_map.get(tag)
                                if audiotype is not None and hasattr(avatar_session, "set_custom_state"):
                                    logger.info(f"llm triggered action: [{tag}] -> audiotype={audiotype}")
                                    avatar_session.set_custom_state(audiotype, speak_voice_text=False)
                                remainder = prefix_buf[m.end():]
                            else:
                                remainder = prefix_buf
                            tag_resolved = True
                            _flush_text(remainder)
                        elif len(stripped) > 24:
                            tag_resolved = True
                            _flush_text(prefix_buf)
                    else:
                        tag_resolved = True
                        _flush_text(prefix_buf)
                else:
                    _flush_text(msg)
        if not tag_resolved and prefix_buf:
            _flush_text(prefix_buf)
        end = time.perf_counter()
        logger.info(f"llm Time to last chunk: {end-start}s")
        if result.strip():
            avatar_session.put_msg_txt(result.strip(), datainfo)

    except Exception as e:
        logger.exception('llm exceptiopn:')
        return


def paraphrase_product_script(product: dict, opt, temperature: float = 0.4) -> dict:
    """Lightly vary a product pitch script using LLM at low temperature (0.3-0.5)
    while strictly preserving product code, name, brand, price, and key description facts.
    Intended to be spoken via `type: "echo"` (avatar_session.put_msg_txt).
    """
    code = str(product.get("code") or "").strip()
    name = str(product.get("name") or "").strip()
    brand = str(product.get("brand") or "").strip()
    price_display = str(product.get("price_display") or product.get("price") or "").strip()
    description = str(product.get("description") or "").strip()
    base_script = str(product.get("base_script") or "").strip()

    if not base_script:
        parts = []
        if code:
            parts.append(f"Mã {code}")
        if name:
            parts.append(name)
        if brand:
            parts.append(f"của nhãn hàng {brand}")
        if description:
            parts.append(description)
        if price_display:
            parts.append(f"giá chỉ {price_display}")
        base_script = ", ".join(parts) + "."

    # Clamp temperature to the recommended low range [0.3, 0.5]
    temp = max(0.3, min(0.5, float(temperature)))

    system_prompt = (
        "Bạn là MC livestream bán hàng tiếng Việt chuyên nghiệp, thân thiện.\n"
        "Nhiệm vụ: dựa vào thông tin sản phẩm (description) và kịch bản gốc (base_script), "
        "hãy viết lại một phiên bản biến tấu nhẹ để đọc tự nhiên như văn nói.\n"
        "QUY TẮC BẮT BUỘC:\n"
        "1. GIỮ NGUYÊN 100% toàn bộ thông tin sự thật: mã sản phẩm, tên sản phẩm, nhãn hàng, giá bán và công dụng/thông số chính.\n"
        "2. KHÔNG bịa thêm khuyến mãi, quà tặng, phần trăm giảm giá hoặc thông số không có trong dữ liệu.\n"
        "3. CHỈ thay đổi nhẹ câu mở đầu, câu kêu gọi chốt đơn/bình luận mã sản phẩm, hoặc 1-2 từ đệm tự nhiên.\n"
        "4. Chỉ viết tiếng Việt thuần (không lẫn chữ Hán), không dùng markdown, không dùng emoji, không gắn tag [EXPLAIN]/[WAVE].\n"
        "5. Trả về duy nhất đoạn lời thoại hoàn chỉnh (2-4 câu ngắn gọn để đọc TTS)."
    )

    user_prompt = (
        f"Mã sản phẩm: {code}\n"
        f"Tên sản phẩm: {name}\n"
        f"Nhãn hàng: {brand}\n"
        f"Giá bán: {price_display}\n"
        f"Mô tả (description): {description}\n"
        f"Kịch bản gốc (base_script): {base_script}\n\n"
        "Hãy biến tấu nhẹ đoạn lời thoại trên theo đúng quy tắc:"
    )

    try:
        client = _llm_client(opt)
        model = _llm_model(opt)
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temp,
            max_tokens=280,
        )
        raw = (completion.choices[0].message.content or "").strip()
        # Strip accidental quotes, markdown, or action tags
        cleaned = _ANY_ACTION_TAG_RE.sub("", raw).strip().strip('"').strip("'").replace("*", "")

        # Guardrail: ensure product code and price digits are preserved verbatim
        digits_price = re.sub(r"\D", "", price_display)
        cleaned_digits = re.sub(r"\D", "", cleaned)
        code_ok = (not code) or (code in cleaned)
        price_ok = (not digits_price) or (digits_price in cleaned_digits)

        if cleaned and code_ok and price_ok:
            return {
                "script": cleaned,
                "used_fallback": False,
                "temperature": temp,
            }
        logger.warning(
            f"paraphrase_product_script guardrail fallback (code_ok={code_ok}, price_ok={price_ok}): {cleaned[:160]}"
        )
    except Exception as e:
        logger.warning(f"paraphrase_product_script LLM failed, falling back to base_script: {e}")

    return {
        "script": base_script,
        "used_fallback": True,
        "temperature": temp,
    }
