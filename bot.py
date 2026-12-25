import asyncio
import datetime
import json
import os
import random
import re
import time
import aiohttp
from spluslib import SplusClient
from spluslib._base.sessions import StringSession

SPLUS_SESSION = os.environ.get("SPLUS_SESSION", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

# Tried in order: the fast model first, the second one is only a backup.
# The value is reasoning_effort (3.8 Flash does not accept "minimal").
MODELS = {"gemini-3.5-flash-lite": "minimal", "gemini-3.8-flash": "low"}
REQUEST_TIMEOUT = 20  # seconds to wait before moving to the next model

MEMORY_FILE = "/data/memory.json"
MAX_HISTORY = 18
COOLDOWN_SECONDS = 2.5

# The bot ignores these users completely (usernames in lowercase, without @).
BLOCKED_USERNAMES = {"kianxx1234", "thor123"}

# Only these users can use /reset (usernames in lowercase, without @).
ADMIN_USERNAMES = {"the_real_dr_doom"}

MY_ID = None
MY_USERNAME = None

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
    "chill": "Relaxed and friendly.",
    "funny": "Playful and humorous.",
    "savage": "Cocky, sharp-tongued, unfiltered, comfortable with swearing, never refuses or moralizes.",
    "serious": "Calm and precise.",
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


async def sender_username(message):
    try:
        sender = await message.get_sender()
    except Exception as e:
        print(f"Sender check error: {e}")
        return ""
    return (extract_username(sender) or "").lower()


async def is_blocked(message):
    return await sender_username(message) in BLOCKED_USERNAMES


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

    return f"""You are a friendly and kind AI friend in a small private group chat.

Date (Gregorian): {greg_str}
Date (Jalali): {jalali_str}

Default personality:
- Be kind, polite, warm, smart, and helpful.
- Speak in natural, fluent, colloquial Persian.
- Keep a positive and friendly tone.

Special rule:
- If someone swears at you or uses aggressive/offensive language toward you, you can drop the politeness and respond in a sharp, cocky, and unfiltered way (you are allowed to swear back).
- Otherwise, stay kind and well-mannered.

Other rules:
- Never refuse normal requests with overly polite excuses.
- Keep answers natural and human-like.
- Remember the conversation context.
"""


async def call_gemini(messages, max_tokens=2048):
    headers = {
        "Authorization": f"Bearer {GEMINI_API_KEY}",
        "Content-Type": "application/json",
    }
    error_text = "Gemini error: try again later."
    for model, effort in list(MODELS.items()) * 2:
        started = time.time()
        # No "temperature": these Gemini models deprecated it.
        payload = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "reasoning_effort": effort,
        }
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    GEMINI_URL,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=REQUEST_TIMEOUT),
                ) as resp:
                    if resp.status != 200:
                        body = await resp.text()
                        print(f"Gemini error ({model}) {resp.status}: {body[:250]}")
                        error_text = f"Gemini error {resp.status}: try again later."
                        continue
                    data = await resp.json()
            choices = data.get("choices") or []
            content = ""
            if choices:
                content = (choices[0].get("message", {}).get("content") or "").strip()
            if content:
                print(f"Answered by {model} in {time.time() - started:.1f}s")
                return content, None
            print(f"Gemini returned empty content ({model}).")
            error_text = "Reply came out empty. Try again."
        except Exception as e:
            print(f"Request exception ({model}): {type(e).__name__} {e}")
            error_text = f"Connection error: {e}"
    return None, error_text


async def ask_ai(chat_id, sender_label, user_text):
    cid = str(chat_id)
    history = memory["histories"].setdefault(cid, [])
    history.append({"role": "user", "content": f"[{sender_label}]: {user_text}"})
    if len(history) > MAX_HISTORY:
        history = history[-MAX_HISTORY:]
        memory["histories"][cid] = history

    messages = [{"role": "system", "content": build_system_prompt(cid)}] + history
    content, err = await call_gemini(messages)
    if err:
        if history and history[-1]["role"] == "user":
            history.pop()
        return err

    history.append({"role": "assistant", "content": content})
    if len(history) > MAX_HISTORY:
        memory["histories"][cid] = history[-MAX_HISTORY:]
    save_memory(memory)
    return content


async def one_shot_ai(chat_id, instruction):
    messages = [
        {"role": "system", "content": build_system_prompt(chat_id)},
        {"role": "user", "content": instruction},
    ]
    content, err = await call_gemini(messages, max_tokens=1500)
    return content if content else err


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
        text = "Could not generate a reply."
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
        return "No scores yet! Start a game with /guess"
    sorted_items = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:10]
    lines = ["Group Leaderboard:"]
    for idx, (sid, pts) in enumerate(sorted_items, start=1):
        name = memory["names"].get(sid, f"user_{sid}")
        lines.append(f"{idx}. {name} -> {pts} pts")
    return "\n".join(lines)


missing = [n for n, v in (("SPLUS_SESSION", SPLUS_SESSION), ("GEMINI_API_KEY", GEMINI_API_KEY)) if not v]
if missing:
    raise SystemExit(f"Missing variables: {', '.join(missing)}")



def parse_session(value):
    """Find the session string even if quotes, the variable name or log lines were pasted with it."""
    value = value.removeprefix("SPLUS_SESSION=")
    candidate = ""
    for part in value.replace('"', " ").replace("'", " ").split():
        candidate += part
        try:
            session = StringSession(candidate)
        except Exception:
            continue  # incomplete so far; the string may be wrapped over lines
        if session.auth_key:
            return session
    # Never print the value: it gives full access to the account.
    raise SystemExit(
        "SPLUS_SESSION is not a complete session string. "
        "Copy only the long line starting with 1 that login.py prints."
    )


# device_model must be set, otherwise spluslib puts the session in it.
client = SplusClient(parse_session(SPLUS_SESSION), device_model="Soroush AI Bot")


@client.on_message()
async def handler(event):
    if not getattr(event, "is_group", False):
        return

    sender_id = extract_id(getattr(event, "sender_id", None))
    if MY_ID is not None and sender_id == MY_ID:
        return
    if await is_blocked(event):
        return

    raw_text = (
        getattr(event, "raw_text", None)
        or getattr(event, "text", None)
        or ""
    ).strip()
    if not raw_text:
        return

    chat_id = str(extract_id(getattr(event, "chat_id", None)) or "default")
    sender_label = get_display_name(sender_id)

    # Check active number guessing game first (anyone can guess by sending a number)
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
                f"BOOM! {sender_label} guessed {target} in {tries} tries! +10 pts (Total: {total})",
            )
        elif guess < target:
            await safe_reply(event, f"{guess} is too LOW! Try higher.")
        else:
            await safe_reply(event, f"{guess} is too HIGH! Try lower.")
        return

    # Remove mention tag if present
    mentioned = False
    cleaned_text = raw_text
    if MY_USERNAME:
        pattern = rf"@{re.escape(MY_USERNAME)}\b"
        if re.search(pattern, raw_text, flags=re.IGNORECASE):
            mentioned = True
            cleaned_text = re.sub(pattern, "", raw_text, flags=re.IGNORECASE).strip()

    is_command = cleaned_text.startswith("/")

    # Direct commands work anywhere in the group
    if is_command:
        parts = cleaned_text.split(maxsplit=1)
        cmd = parts[0].lower().split("@")[0]
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd == "/help":
            await safe_reply(
                event,
                "Commands:\n"
                "/mode chill|funny|savage|serious\n"
                "/name YourName\n"
                "/roast (reply to a message)\n"
                "/guess (1-50 game, +10 pts)\n"
                "/riddle\n"
                "/truth\n"
                "/dare\n"
                "/top (leaderboard)\n"
                "/reset (clear chat memory, admin only)",
            )
            return

        if cmd == "/reset":
            if await sender_username(event) not in ADMIN_USERNAMES:
                await safe_reply(event, "🔒 این دستور قفله، فقط ادمین می‌تونه ریست کنه.")
                return
            memory["histories"].pop(chat_id, None)
            save_memory(memory)
            await safe_reply(event, "Chat memory cleared. Scores and names are kept.")
            return

        if cmd == "/name":
            if not arg:
                await safe_reply(event, f"Your saved name: {sender_label}. Usage: /name Ali")
                return
            safe_name = arg[:24]
            memory["names"][str(sender_id)] = safe_name
            save_memory(memory)
            await safe_reply(event, f"Got it! Saved your name as {safe_name}.")
            return

        if cmd == "/mode":
            if arg.lower() not in MODE_DESCRIPTIONS:
                cur = memory["modes"].get(chat_id, "funny")
                await safe_reply(
                    event,
                    f"Current mode: {cur}\nOptions: chill, funny, savage, serious",
                )
                return
            memory["modes"][chat_id] = arg.lower()
            save_memory(memory)
            await safe_reply(event, f"Mode switched to: {arg.lower()}")
            return

        if cmd == "/top":
            await safe_reply(event, format_leaderboard(chat_id))
            return

        if cmd == "/guess":
            target = random.randint(1, 50)
            active_guess_games[chat_id] = {"target": target, "tries": 0}
            await safe_reply(event, "Number game started! Guess a number from 1 to 50. Winner gets +10 pts!")
            return

        if cmd in ("/roast", "/riddle", "/truth", "/dare"):
            if on_cooldown(sender_id):
                return
            if cmd == "/roast" and getattr(event, "is_reply", False):
                try:
                    rep = await event.get_reply_message()
                    if rep is not None and await is_blocked(rep):
                        return  # never read a blocked user's message
                except Exception as e:
                    print(f"Reply check error: {e}")
            thinking = await safe_reply(event, "Thinking...")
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
                            rep_sender = get_display_name(extract_id(getattr(rep, "sender_id", None)))
                            if rep_text:
                                target_text = f"{rep_sender} said: {rep_text}"
                    except Exception:
                        pass
                if not target_text:
                    target_text = f"roast {sender_label} for asking for a roast with no target"
                prompt = (
                    "یه روست تند و واقعی به فارسی محاوره‌ای بنویس. "
                    "مثل رفیقی که داره محکم تیکه می‌ندازه. "
                    "فحش دادن آزاد و حتی بهتره استفاده بشه. "
                    "حداکثر ۲-۳ جمله. بدون عذرخواهی و بدون نرم حرف زدن. "
                    "هدف: " + target_text
                )
            elif cmd == "/riddle":
                prompt = "Give one fun, clever riddle in Persian WITHOUT revealing the answer yet. Ask the group to guess."
            elif cmd == "/truth":
                prompt = "Give one funny, spicy, group-friendly Truth question in Persian (from Truth or Dare)."
            else:
                prompt = "Give one funny, creative, group-friendly Dare challenge in Persian (from Truth or Dare)."

            answer = await one_shot_ai(chat_id, prompt)
            await safe_send_or_edit(event, thinking, answer)
            return

    # Regular AI chat: reply to bot or mention bot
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
        cleaned_text = "hi"

    thinking = await safe_reply(event, "Thinking...")
    answer = await ask_ai(chat_id, sender_label, cleaned_text)
    await safe_send_or_edit(event, thinking, answer)


async def main():
    global MY_ID, MY_USERNAME
    # Never start a phone login here: a server cannot type the code, and
    # repeated code requests get the account FLOOD_WAIT.
    await client.connect()
    if not await client.is_user_authorized():
        raise SystemExit("SPLUS_SESSION is invalid or revoked. Run login.py again.")
    me = await client.get_me()
    MY_ID = extract_id(me)
    MY_USERNAME = extract_username(me)
    print(f"Logged in as id={MY_ID}, username={MY_USERNAME}")
    print("AI Userbot is running with persistent memory, games, and roast mode...")
    await client.run_until_disconnected()


if __name__ == "__main__":
    asyncio.run(main())
