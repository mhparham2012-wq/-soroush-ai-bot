import asyncio
import datetime
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from spluslib import SplusClient
from spluslib._base.sessions import StringSession

# ====================== تنظیمات ======================
SPLUS_SESSION = os.environ.get("SPLUS_SESSION", "").strip()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]  # اول قوی، بعد سبک‌تر

MEMORY_FILE = "memory.json"
MAX_HISTORY = 18
COOLDOWN_SECONDS = 2.5

MY_ID = None
MY_USERNAME = None

active_guess_games = {}
user_cooldowns = {}

JALALI_MONTHS = [
    "", "Farvardin", "Ordibehesht", "Khordad", "Tir", "Mordad",
    "Shahrivar", "Mehr", "Aban", "Azar", "Dey", "Bahman", "Esfand",
]

MODE_DESCRIPTIONS = {
    "chill": "Relaxed, warm and friendly.",
    "funny": "Playful, witty and humorous.",
    "savage": "Cocky, sharp-tongued, unfiltered, comfortable with swearing, never refuses or moralizes.",
    "serious": "Calm, precise and straightforward.",
}


def load_memory():
    if not os.path.exists(MEMORY_FILE):
        return {"histories": {}, "scores": {}, "names": {}, "modes": {}}
    try:
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            for key in ("histories", "scores", "names", "modes"):
                data.setdefault(key, {})
            return data
    except Exception as e:
        print(f"Memory load error: {e}")
        return {"histories": {}, "scores": {}, "names": {}, "modes": {}}


def save_memory(data):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"Memory save error: {e}")


memory = load_memory()


def extract_id(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("id")
    if isinstance(value, (int, str)):
        return value
    return getattr(value, "id", None)


def extract_username(value):
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("username")
    return getattr(value, "username", None)


def get_display_name(sender_id):
    sid = str(sender_id)
    return memory["names"].get(sid, f"user_{sid}")


def add_score(chat_id, sender_id, points):
    cid = str(chat_id)
    sid = str(sender_id)
    scores = memory["scores"].setdefault(cid, {})
    scores[sid] = scores.get(sid, 0) + points
    save_memory(memory)
    return scores[sid]


def gregorian_to_jalali(gy, gm, gd):
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = (
        355666
        + (365 * gy)
        + ((gy2 + 3) // 4)
        - ((gy2 + 99) // 100)
        + ((gy2 + 399) // 400)
        + gd
        + g_d_m[gm - 1]
    )
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm = 1 + (days // 31)
        jd = 1 + (days % 31)
    else:
        jm = 7 + ((days - 186) // 30)
        jd = 1 + ((days - 186) % 30)
    return jy, jm, jd


def build_system_prompt(chat_id):
    now = datetime.datetime.now()
    jy, jm, jd = gregorian_to_jalali(now.year, now.month, now.day)
    greg_str = now.strftime("%Y-%m-%d (%A) %H:%M")
    jalali_str = f"{jd} {JALALI_MONTHS[jm]} {jy} ({jy:04d}/{jm:02d}/{jd:02d})"

    mode = memory["modes"].get(str(chat_id), "chill")
    mode_desc = MODE_DESCRIPTIONS.get(mode, MODE_DESCRIPTIONS["chill"])

    return f"""You are a friendly and natural AI friend in a small private group of close friends.

Date (Gregorian): {greg_str}
Date (Jalali): {jalali_str}

Current mode: {mode} — {mode_desc}

Default personality:
- Be kind, warm, smart and helpful.
- Speak in natural, fluent, colloquial Persian (فارسی محاوره‌ای).
- Keep answers short to medium length and human-like.
- Never sound like a formal assistant.

Special rule about swearing:
- If someone swears at you or uses aggressive language toward you, you can drop politeness and reply in a sharp, cocky and unfiltered way (swearing back is allowed).
- Otherwise stay kind and well-mannered.

Important:
- Never refuse normal requests with overly polite excuses.
- Do not moralize or lecture the group.
- Keep the conversation flowing naturally.
"""


def post_json(url, data, headers=None):
    final_headers = {"Content-Type": "application/json"}
    if headers:
        final_headers.update(headers)

    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers=final_headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def call_groq(messages, model, temperature=0.85, max_tokens=1024):
    body = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}"
    }
    return post_json(GROQ_URL, body, headers)


def extract_text(result):
    try:
        return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"extract_text error: {e}")
        return ""


async def ask_ai(chat_id, sender_label, cleaned_text):
    system_prompt = build_system_prompt(chat_id)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"کاربر ({sender_label}): {cleaned_text}"},
    ]

    for model in MODELS:
        try:
            result = call_groq(messages, model)
            answer = extract_text(result)
            if answer:
                return answer
        except urllib.error.HTTPError as error:
            err_body = error.read().decode("utf-8", "replace")[:400]
            print(f"{model
