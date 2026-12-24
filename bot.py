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
GEMINI_API_KEY = os.environ.get(
    "GEMINI_API_KEY",
    "AQ.Ab8RN6J2zigZ8fGH1kpnIyjYmJeuU2ilq7S_n7Jpjl3JAcqlRg"
).strip()

# اول مدل قوی‌تر، بعد مدل سبک‌تر (fallback)
MODELS = ["gemini-3.8-flash", "gemini-3.5-flash-lite"]
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"

MEMORY_FILE = "memory.json"
MAX_HISTORY = 18
COOLDOWN_SECONDS = 2.5

MY_ID = None
MY_USERNAME = None

# حافظه conversation برای Gemini
interaction_history = {}

# In-memory active games and cooldowns
active_guess_games = {}
user_cooldowns = {}

JALALI_MONTHS = [
    "",
    "Farvardin",
    "Ordibehesht",
    "Khordad",
    "Tir",
    "Mordad",
    "Shahrivar",
    "Mehr",
    "Aban",
    "Azar",
    "Dey",
    "Bahman",
    "Esfand",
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
    request = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def call_gemini(model, chat_id, text, system_prompt):
    body = {
        "model": model,
        "input": text,
        "system_instruction": system_prompt,
    }
    headers = {"x-goog-api-key": GEMINI_API_KEY}

    if chat_id in interaction_history:
        body["previous_interaction_id"] = interaction_history[chat_id]

    try:
        return post_json(GEMINI_URL, body, headers)
    except urllib.error.HTTPError as error:
        if error.code in (400, 403, 404) and body.pop("previous_interaction_id", None):
            interaction_history.pop(chat_id, None)
            return post_json(GEMINI_URL, body, headers)
        raise


def extract_text(result):
    texts = []
    for step in result.get("steps", []):
        if step.get("type") == "user_input":
            texts = []
        elif step.get("type") == "model_output":
            for part in step.get("content", []):
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
    return "".join(texts).strip()


async def ask_ai(chat_id, sender_label, cleaned_text):
    system_prompt = build_system_prompt(chat_id)
    full_prompt = f"کاربر ({sender_label}): {cleaned_text}"

    for model in MODELS:
        try:
            result = call_gemini(model, chat_id, full_prompt, system_prompt)
            answer = extract_text(result)
            if answer:
                interaction_history[chat_id] = result.get("id")
                return answer
        except urllib.error.HTTPError as error:
            err_body = error.read().decode("utf-8", "replace")[:300]
            print(f"{model} HTTP {error.code}: {err_body}")
            continue
        except Exception as e:
            print(f"{model} error: {e}")
            continue

    return "الان نتونستم جواب بدم، یه کم دیگه دوباره امتحان کن."


async def one_shot_ai(chat_id, instruction):
    """برای دستورات یک‌بارمصرف مثل /roast و /riddle"""
    system_prompt = build_system_prompt(chat_id)

    for model in MODELS:
        try:
            result = call_gemini(model, chat_id, instruction, system_prompt)
            answer = extract_text(result)
            if answer:
                return answer
        except Exception as e:
            print(f"one_shot {model} error: {e}")
            continue

    return "نتونستم چیزی بسازم، دوباره امتحان کن."


async def safe_reply(event, text):
    if not text or not str(text).strip():
        return
    try:
        return await event.reply(str(text))
    except Exception as e:
        print(f"Reply error: {e}")
        return None


async def safe_send_or_edit(event, thinking_msg, text):
    if not text or not str(text).strip():
        text = "نتونستم جواب بدم."
    try:
        if thinking_msg is not None and hasattr(thinking_msg, "edit"):
            await thinking_msg.edit(str(text))
            return
    except Exception:
        pass
    await safe_reply(event, text)


def on_cooldown(sender_id):
    now = time.time()
    last = user_cooldowns.get(str(sender_id), 0)
    if now - last < COOLDOWN_SECONDS:
        return True
    user_cooldowns[str(sender_id)] = now
    return False


def format_leaderboard(chat_id):
    cid = str(chat_id)
    scores = memory["scores"].get(cid, {})
    if not scores:
        return "هنوز امتیازی ثبت نشده. با /guess شروع کن!"
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
    lines = ["جدول امتیاز گروه:"]
    for idx, (sid, pts) in enumerate(sorted_items, start=1):
        name = memory["names"].get(sid, f"user_{sid}")
        lines.append(f"{idx}. {name} → {pts} امتیاز")
    return "\n".join(lines)


# چک کردن متغیرهای ضروری
if not SPLUS_SESSION:
    raise SystemExit("SPLUS_SESSION is missing.")
if not GEMINI_API_KEY:
    raise SystemExit("GEMINI_API_KEY is missing.")


def parse_session(value):
    """Find the session string even if quotes or extra text were pasted with it."""
    value = value.removeprefix("SPLUS_SESSION=")
    candidate = ""
    for part in value.replace('"', " ").replace("'", " ").split():
        candidate += part
        try:
            session = StringSession(candidate)
        except Exception:
            continue
        if session.auth_key:
            return session
    raise SystemExit(
        "SPLUS_SESSION is not a complete session string. "
        "Copy only the long line starting with 1 that login.py prints."
    )


client = SplusClient(parse_session(SPLUS_SESSION), device_model="Soroush AI Bot")


@client.on_message()
async def handler(event):
    if not getattr(event, "is_group", False):
        return

    sender_id = extract_id(getattr(event, "sender_id", None))
    if MY_ID is not None and sender_id == MY_ID:
        return

    raw_text = (
        getattr(event, "raw_text", None)
        or getattr(event, "text", None)
        or getattr(event, "message", None)
        or ""
    ).strip()
    if not raw_text:
        return

    chat_id = str(extract_id(getattr(event, "chat_id", None)) or "default")
    sender_label = get_display_name(sender_id)

    # بازی حدس عدد
    if chat_id in active_guess_games and raw_text.isdigit():
        guess = int(raw_text)
        game = active_guess_games[chat_id]
        target = game["target"]
        game["tries"] += 1
        if guess == target:
            tries = game["tries"]
            del active_guess_games[chat_id]
            total = add_score(chat_id, sender_id, 10)
            await safe_reply(
                event,
                f"ترکوندی! {sender_label} عدد {target} رو تو {tries} حدس زد! +۱۰ امتیاز (کل: {total})",
            )
        elif guess < target:
            await safe_reply(event, f"{guess} خیلی کمه! بالاتر بگو.")
        else:
            await safe_reply(event, f"{guess} خیلی زیاده! پایین‌تر بگو.")
        return

    # تشخیص تگ شدن
    mentioned = False
    cleaned_text = raw_text
    if MY_USERNAME:
        pattern = rf"@{re.escape(MY_USERNAME)}\b"
        if re.search(pattern, raw_text, flags=re.IGNORECASE):
            mentioned = True
            cleaned_text = re.sub(pattern, "", raw_text, flags=re.IGNORECASE).strip()

    is_command = cleaned_text.startswith("/")

    # دستورات
    if is_command:
        parts = cleaned_text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0]
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            await safe_reply(
                event,
                "دستورات:\n"
                "/mode chill|funny|savage|serious\n"
                "/name اسمت\n"
                "/roast (ریپلای روی پیام)\n"
                "/guess (بازی ۱ تا ۵۰)\n"
                "/riddle\n"
                "/truth\n"
                "/dare\n"
                "/top\n"
                "/reset",
            )
            return

        if cmd == "/reset":
            memory["histories"].pop(chat_id, None)
            interaction_history.pop(chat_id, None)
            save_memory(memory)
            await safe_reply(event, "حافظه این چت پاک شد.")
            return

        if cmd == "/name":
            if not arg:
                await safe_reply(event, f"اسم فعلی‌ت: {sender_label}\nاستفاده: /name علی")
                return
            safe_name = arg[:24]
            memory["names"][str(sender_id)] = safe_name
            save_memory(memory)
            await safe_reply(event, f"باشه، اسمت شد: {safe_name}")
            return

        if cmd == "/mode":
            if arg.lower() not in MODE_DESCRIPTIONS:
                cur = memory["modes"].get(chat_id, "chill")
                await safe_reply(
                    event,
                    f"حالت فعلی: {cur}\nگزینه‌ها: chill, funny, savage, serious",
                )
                return
            memory["modes"][chat_id] = arg.lower()
            save_memory(memory)
            await safe_reply(event, f"حالت تغییر کرد به: {arg.lower()}")
            return

        if cmd == "/top":
            await safe_reply(event, format_leaderboard(chat_id))
            return

        if cmd == "/guess":
            target = random.randint(1, 50)
            active_guess_games[chat_id] = {"target": target, "tries": 0}
            await safe_reply(event, "بازی شروع شد! یه عدد از ۱ تا ۵۰ حدس بزن. برنده +۱۰ امتیاز می‌گیره.")
            return

        if cmd in ("/roast", "/riddle", "/truth", "/dare"):
            if on_cooldown(sender_id):
                return
            thinking = await safe_reply(event, "دارم فکر می‌کنم...")

            if cmd == "/roast":
                target_text = arg
                if getattr(event, "is_reply", False):
                    try:
                        rep = await event.get_reply_message()
                        if rep is not None:
                            rep_text = (
                                getattr(rep, "raw_text", None)
                                or getattr(rep, "text", None)
                                or ""
                            ).strip()
                            rep_sender = get_display_name(
                                extract_id(getattr(rep, "sender_id", None))
                            )
                            if rep_text:
                                target_text = f"{rep_sender} گفته: {rep_text}"
                    except Exception:
                        pass
                if not target_text:
                    target_text = f"خود {sender_label}"
                prompt = (
                    "یه روست تند و واقعی به فارسی محاوره‌ای بنویس. "
                    "مثل رفیقی که داره محکم تیکه می‌ندازه. "
                    "فحش دادن آزاده. حداکثر ۲-۳ جمله. بدون عذرخواهی. "
                    f"هدف: {target_text}"
                )
            elif cmd == "/riddle":
                prompt = "یه چیستان بامزه و باهوش به فارسی بگو، ولی جوابش رو نگو. از گروه بخواه حدس بزنن."
            elif cmd == "/truth":
                prompt = "یه سوال حقیقت (Truth) بامزه و کمی تند برای گروه دوستونه به فارسی بگو."
            else:
                prompt = "یه چالش جرات (Dare) خلاق و بامزه برای گروه دوستونه به فارسی بگو."

            answer = await one_shot_ai(chat_id, prompt)
            await safe_send_or_edit(event, thinking, answer)
            return

    # چت عادی فقط وقتی تگ یا ریپلای شده
    should_reply = mentioned
    if not should_reply and getattr(event, "is_reply", False):
        try:
            reply_msg = await event.get_reply_message()
            if reply_msg is not None and extract_id(getattr(reply_msg, "sender_id", None)) == MY_ID:
                should_reply = True
        except Exception as e:
            print(f"Reply check error: {e}")

    if not should_reply:
        return

    if on_cooldown(sender_id):
        return

    if not cleaned_text:
        cleaned_text = "سلام"

    thinking = await safe_reply(event, "دارم فکر می‌کنم...")
    answer = await ask_ai(chat_id, sender_label, cleaned_text)
    await safe_send_or_edit(event, thinking, answer)


async def main():
    global MY_ID, MY_USERNAME
    await client.connect()
    if not await client.is_user_authorized():
        raise SystemExit("SPLUS_SESSION is invalid or revoked. Run login.py again.")
    me = await client.get_me()
    MY_ID = extract_id(me)
    MY_USERNAME = extract_username(me)
    print(f"Logged in as id={MY_ID}, username={MY_USERNAME}")
    print("AI Userbot is running with Gemini...")
    await client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
