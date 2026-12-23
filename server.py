"""
Voice test app: browser mic -> ElevenLabs Scribe (live STT) -> local vLLM (gemma)
-> ElevenLabs Text-to-Dialogue WebSocket (eleven_v4_turbo) -> browser speaker.

Run:  python server.py   then open http://localhost:8000
"""

import asyncio
import base64
import hashlib
import json
import os
import random
import re
import struct
import time
from array import array
from pathlib import Path
from urllib.parse import urlencode

import httpx
import uvicorn
import websockets
from dotenv import load_dotenv
from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from websockets.protocol import State

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


ELEVEN_KEY = env("ELEVENLABS_API_KEY")
VOICE_ID = env("VOICE_ID", "ALCIIw5qAlLDox8iBl0U")
TTS_MODEL = env("TTS_MODEL", "eleven_v4_turbo")
TTS_STABILITY = float(env("TTS_STABILITY", "0.45"))
TTS_SIMILARITY = float(env("TTS_SIMILARITY", "0.75"))
TTS_LANGUAGE = env("TTS_LANGUAGE")
STT_MODEL = env("STT_MODEL", "scribe_v3_live")
STT_LANGUAGE = env("STT_LANGUAGE", "hi")
VAD_SILENCE_SECS = env("VAD_SILENCE_SECS", "0.7")
VLLM_URL = env("VLLM_URL", "http://localhost:8010/v1").rstrip("/")
VLLM_MODEL = env("VLLM_MODEL")
VLLM_API_KEY = env("VLLM_API_KEY", "EMPTY")
LLM_TEMPERATURE = float(env("LLM_TEMPERATURE", "0.8"))
LLM_MAX_TOKENS = int(env("LLM_MAX_TOKENS", "160"))
SYSTEM_AS_USER = env("SYSTEM_AS_USER", "0") == "1"
PORT = int(env("PORT", "8000"))
# If her voice has not started this many ms after you stop talking, play a short
# pre-made filler ("हम्म…") so there is no dead silence. 0 = off.
FILLER_AFTER_MS = int(env("FILLER_AFTER_MS", "900"))
FILLERS = [f.strip() for f in env("FILLERS", "हम्म…|अच्छा…|हाँ जी…|जी, एक second…").split("|") if f.strip()]
FILLER_CACHE_DIR = BASE_DIR / "filler_cache"
# 1 = first piece is spoken at once, the rest of the reply is sent together so the
# voice flows like one breath instead of restarting its tone every sentence.
TTS_JOIN = env("TTS_JOIN", "1") == "1"
JOIN_MAX_CHARS = 220
# Voice tags like [laughs] / [sighs]. 0 = strip them all.
EMOTION_TAGS = env("EMOTION_TAGS", "1") == "1"
ALLOWED_TAGS = {"laughs", "giggles", "chuckles", "sighs", "curious", "excited"}

ELEVEN_WS = "wss://api.elevenlabs.io"
MIC_SAMPLE_RATE = 16000
TTS_SAMPLE_RATE = 24000
KEEPALIVE_SECS = 8  # ElevenLabs closes an idle TTS socket after 20s
MAX_HISTORY = 24

# Hidden first message so the model opens the call like a real outbound call.
GREETING_TRIGGER = '(Call connect ho gaya hai. Student ne phone uthaya aur bola: "Hello?")'

# Short sounds that mean "I'm listening", not "stop and answer me".
BACKCHANNELS = {
    "hmm", "hm", "hmmm", "haan", "han", "ha", "haa", "ji", "haan ji", "ha ji", "ok", "okay",
    "acha", "achha", "accha", "theek", "thik", "theek hai", "right", "yes", "yeah", "uh huh",
    "हम्म", "हम", "हाँ", "हां", "हा", "जी", "हाँ जी", "हां जी", "अच्छा", "ओके", "ठीक", "ठीक है",
}


def log(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)


def load_system_prompt() -> str:
    # Read fresh on every call so edits to the txt files apply without a restart.
    prompt = (BASE_DIR / "prompt.txt").read_text(encoding="utf-8")
    info_lines = (BASE_DIR / "college_info.txt").read_text(encoding="utf-8").splitlines()
    info = "\n".join(l for l in info_lines if not l.lstrip().startswith("#")).strip()
    return prompt.replace("{{COLLEGE_INFO}}", info)


def is_backchannel(text: str) -> bool:
    t = re.sub(r"[^\w\s\u0900-\u097F]", " ", text.lower())
    t = " ".join(t.split())
    return t in BACKCHANNELS


EMOJI_RE = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")
STAGE_RE = re.compile(r"\([^)]*\)")
TAG_RE = re.compile(r"\[([^\[\]]{1,30})\]")


def _keep_tag(m) -> str:
    # Only a few voice tags are passed to the TTS; anything else in [..] is dropped.
    name = m.group(1).strip().lower()
    return f"[{name}]" if EMOTION_TAGS and name in ALLOWED_TAGS else ""


def clean_for_speech(text: str) -> str:
    text = text.replace("*", "").replace("#", "").replace("`", "").replace("_", " ")
    text = EMOJI_RE.sub("", text)
    text = STAGE_RE.sub("", text)  # drop "(smiling)" style directions
    text = TAG_RE.sub(_keep_tag, text)
    return " ".join(text.split())


class Chunker:
    """Cuts streamed LLM text into speakable pieces: whole sentences, plus an early
    cut at a comma for the first piece so the voice starts sooner."""

    SENT_END = re.compile(r"[.!?।…]+[\"')\]]*(?=\s)|\n+")

    def __init__(self):
        self.buf = ""
        self.count = 0

    def feed(self, text: str):
        self.buf += text
        out = []
        while True:
            cut = self._find_cut()
            if cut is None:
                break
            piece, self.buf = self.buf[:cut].strip(), self.buf[cut:].lstrip()
            if piece:
                out.append(piece)
                self.count += 1
        return out

    def _find_cut(self):
        m = self.SENT_END.search(self.buf)
        if m:
            return m.end()
        if self.count == 0 and len(self.buf) >= 40:
            i = self.buf.rfind(", ")
            if i >= 15:
                return i + 1
        if len(self.buf) >= 180:
            i = self.buf.rfind(" ", 0, 180)
            return i if i > 0 else 180
        return None

    def flush(self):
        piece, self.buf = self.buf.strip(), ""
        return [piece] if piece else []


_model_cache = None


async def resolve_model(http: httpx.AsyncClient) -> str:
    global _model_cache
    if VLLM_MODEL:
        return VLLM_MODEL
    if _model_cache is None:
        r = await http.get(f"{VLLM_URL}/models", headers={"Authorization": f"Bearer {VLLM_API_KEY}"})
        r.raise_for_status()
        _model_cache = r.json()["data"][0]["id"]
    return _model_cache


def tts_url() -> str:
    params = {"model_id": TTS_MODEL, "output_format": f"pcm_{TTS_SAMPLE_RATE}"}
    if TTS_LANGUAGE:
        params["language_code"] = TTS_LANGUAGE
    return f"{ELEVEN_WS}/v1/text-to-dialogue/stream-input?{urlencode(params)}"


def tts_settings() -> dict:
    settings = {"stability": TTS_STABILITY}
    if TTS_MODEL.startswith("eleven_v4"):
        settings["similarity"] = TTS_SIMILARITY
    return settings


# ---------- thinking fillers: synthesised once, cached in memory and on disk ----------
_filler_pcm = {}
_filler_lock = asyncio.Lock()


def _filler_path(text: str) -> Path:
    key = f"{TTS_MODEL}|{VOICE_ID}|{TTS_STABILITY}|{TTS_SIMILARITY}|{text}"
    return FILLER_CACHE_DIR / (hashlib.sha1(key.encode("utf-8")).hexdigest()[:16] + ".pcm")


def trim_silence(pcm: bytes, threshold: int = 400) -> bytes:
    """Cut silence at both ends so the filler starts instantly."""
    if len(pcm) % 2:
        pcm = pcm[:-1]
    s = array("h")
    s.frombytes(pcm)
    i, j = 0, len(s)
    while i < j and abs(s[i]) < threshold:
        i += 1
    while j > i and abs(s[j - 1]) < threshold:
        j -= 1
    pad = int(TTS_SAMPLE_RATE * 0.03)
    return s[max(0, i - pad): min(len(s), j + pad * 4)].tobytes()


async def synth_once(text: str) -> bytes:
    pcm = bytearray()
    async with websockets.connect(
        tts_url(), additional_headers={"xi-api-key": ELEVEN_KEY}, max_size=None, open_timeout=10
    ) as ws:
        await ws.send(json.dumps({
            "voices": [VOICE_ID],
            "voice_settings": tts_settings(),
            "inputs": [{"text": text + " ", "voice_id": VOICE_ID}],
            "flush": True,
        }))
        await ws.send(json.dumps({"close_socket": True}))
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            data = json.loads(raw)
            if data.get("audio"):
                pcm += base64.b64decode(data["audio"])
            elif data.get("is_final"):
                break
            elif data.get("error") or data.get("message"):
                raise RuntimeError(data.get("message") or data.get("error"))
    return trim_silence(bytes(pcm))


async def prepare_fillers():
    if FILLER_AFTER_MS <= 0:
        return
    async with _filler_lock:
        FILLER_CACHE_DIR.mkdir(exist_ok=True)
        for text in FILLERS:
            if text in _filler_pcm:
                continue
            path = _filler_path(text)
            if path.exists():
                _filler_pcm[text] = path.read_bytes()
                continue
            try:  # one at a time: free plans allow very few parallel generations
                pcm = await asyncio.wait_for(synth_once(text), 20)
            except Exception as e:
                log("filler banana fail:", text, repr(e))
                continue
            if pcm:
                _filler_pcm[text] = pcm
                path.write_bytes(pcm)
                log(f"filler ready: {text} ({len(pcm) / 2 / TTS_SAMPLE_RATE:.1f}s)")


class TTSConn:
    def __init__(self, ws):
        self.ws = ws
        self.turn = -1
        self.leftover = b""


class Session:
    def __init__(self, ws: WebSocket):
        self.ws = ws
        self.http = None
        self.model = None
        self.stt = None
        self.spare = None  # asyncio.Task -> TTSConn, pre-opened so a turn starts instantly
        self.active_conns = set()
        self.bg_tasks = set()
        self.history = []
        self.turn = 0
        self.timing = {}
        self.llm_task = None
        self.client_playing = False
        self.system_prompt = load_system_prompt()
        self.closed = False
        self.last_filler = None
        self.filler_enabled = True  # the browser's "Filler" checkbox can switch it off

    # ---------- browser I/O ----------
    async def send_json(self, obj):
        if self.closed:
            return
        try:
            await self.ws.send_text(json.dumps(obj, ensure_ascii=False))
        except Exception:
            self.closed = True

    async def send_audio(self, turn: int, pcm: bytes):
        if self.closed:
            return
        try:
            await self.ws.send_bytes(struct.pack("<I", turn) + pcm)
        except Exception:
            self.closed = True

    async def send_error(self, text: str):
        log("ERROR:", text)
        await self.send_json({"type": "error", "text": text})

    def spawn(self, coro):
        t = asyncio.create_task(coro)
        self.bg_tasks.add(t)
        t.add_done_callback(self.bg_tasks.discard)
        return t

    # ---------- main ----------
    async def run(self):
        if not ELEVEN_KEY:
            await self.send_error(".env me ELEVENLABS_API_KEY nahi mili.")
            return
        self.http = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=5.0))

        try:
            self.model = await resolve_model(self.http)
        except Exception as e:
            await self.send_error(f"vLLM ({VLLM_URL}) se connect nahi ho paya: {e!r}. DGX ka IP/port check kijiye.")
            return
        await self.send_json({"type": "status", "text": f"LLM: {self.model}"})
        await self.send_json({"type": "config", "filler_available": FILLER_AFTER_MS > 0})

        try:
            await self.connect_stt()
        except Exception as e:
            await self.send_error(f"ElevenLabs STT connect nahi hua: {e!r}")
            return

        self.spare = asyncio.create_task(self.open_tts())
        self.history = [{"role": "user", "content": GREETING_TRIGGER}]
        self.start_turn(greeting=True)
        self.spawn(self._prepare_fillers_later())

        tasks = [
            asyncio.create_task(self.stt_loop()),
            asyncio.create_task(self.browser_loop()),
            asyncio.create_task(self.keepalive_loop()),
        ]
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        for t in done:
            if not t.cancelled() and t.exception():
                log("session task error:", repr(t.exception()))

    async def close(self):
        self.closed = True
        if self.llm_task and not self.llm_task.done():
            self.llm_task.cancel()
        for t in list(self.bg_tasks):
            t.cancel()
        if self.stt:
            await self._close_ws(self.stt)
        if self.spare:
            self.spare.cancel()
            if self.spare.done() and not self.spare.cancelled() and not self.spare.exception():
                await self._close_ws(self.spare.result().ws)
        for c in list(self.active_conns):
            await self._close_ws(c.ws)
        if self.http:
            await self.http.aclose()
        log("session closed")

    @staticmethod
    async def _close_ws(ws):
        try:
            await ws.close()
        except Exception:
            pass

    # ---------- speech to text ----------
    async def connect_stt(self):
        params = {
            "model_id": STT_MODEL,
            "audio_format": f"pcm_{MIC_SAMPLE_RATE}",
            "commit_strategy": "vad",
            "vad_silence_threshold_secs": VAD_SILENCE_SECS,
        }
        if STT_LANGUAGE:
            params["language_code"] = STT_LANGUAGE
        url = f"{ELEVEN_WS}/v1/speech-to-text/realtime?{urlencode(params)}"
        self.stt = await websockets.connect(
            url, additional_headers={"xi-api-key": ELEVEN_KEY}, max_size=None, open_timeout=10
        )

    async def stt_loop(self):
        try:
            async for raw in self.stt:
                data = json.loads(raw)
                mt = data.get("message_type", "")
                if mt == "session_started":
                    log("STT session started:", data.get("config", {}).get("model_id"))
                    await self.send_json({"type": "status", "text": "Sun rahi hoon…"})
                elif mt == "partial_transcript":
                    await self.send_json({"type": "partial", "text": data.get("text", "")})
                elif mt == "committed_transcript":
                    text = (data.get("text") or "").strip()
                    if text:
                        await self.on_user_text(text)
                elif "error" in data:
                    await self.send_error(f"STT {mt}: {data.get('error')}")
                elif mt == "warning":
                    log("STT warning:", data.get("warning"))
        except websockets.ConnectionClosed as e:
            await self.send_error(f"STT connection band ho gaya: {e}")

    async def browser_loop(self):
        while True:
            msg = await self.ws.receive()
            if msg["type"] == "websocket.disconnect":
                return
            if msg.get("bytes") is not None:
                await self.stt.send(json.dumps({
                    "message_type": "input_audio_chunk",
                    "audio_base_64": base64.b64encode(msg["bytes"]).decode(),
                    "commit": False,
                    "sample_rate": MIC_SAMPLE_RATE,
                }))
            elif msg.get("text"):
                data = json.loads(msg["text"])
                if data.get("type") == "interrupt":
                    log("barge-in: user ne beech me bola")
                    await self.cancel_turn()
                elif data.get("type") == "playback":
                    self.client_playing = bool(data.get("playing"))
                elif data.get("type") == "settings" and "filler" in data:
                    self.filler_enabled = bool(data["filler"])
                    log("filler", "ON" if self.filler_enabled else "OFF")

    # ---------- turn handling ----------
    async def on_user_text(self, text: str):
        busy = (self.llm_task and not self.llm_task.done()) or self.client_playing
        if busy and is_backchannel(text):
            # "hmm", "haan ji" while she is talking: a human would just keep going.
            await self.send_json({"type": "user", "text": text, "ignored": True})
            return
        log("USER:", text)
        await self.send_json({"type": "user", "text": text})
        await self.cancel_turn()
        if self.history and self.history[-1]["role"] == "user":
            self.history[-1]["content"] += " " + text
        else:
            self.history.append({"role": "user", "content": text})
        self.start_turn()

    def start_turn(self, greeting: bool = False):
        self.turn += 1
        self.timing[self.turn] = {"t0": time.perf_counter(), "llm": None, "audio": None, "filler": None}
        self.llm_task = asyncio.create_task(self.run_turn(self.turn))
        if not greeting and FILLER_AFTER_MS > 0:
            self.spawn(self.maybe_filler(self.turn))

    async def _prepare_fillers_later(self):
        await asyncio.sleep(4)  # let the greeting use the TTS first
        await prepare_fillers()

    async def maybe_filler(self, turn: int):
        """No voice yet after FILLER_AFTER_MS? Say a quick "हम्म…" like a person thinking."""
        await asyncio.sleep(FILLER_AFTER_MS / 1000)
        t = self.timing.get(turn)
        if self.closed or not self.filler_enabled or self.turn != turn or not t or t["audio"] is not None:
            return
        choices = [f for f in FILLERS if f in _filler_pcm and f != self.last_filler]
        if not choices:
            return
        text = random.choice(choices)
        self.last_filler = t["filler"] = text
        log(f"filler turn {turn}: {text}")
        await self.send_json({"type": "assistant_delta", "turn": turn, "text": text})
        await self.send_audio(turn, _filler_pcm[text])

    async def cancel_turn(self):
        task = self.llm_task
        if task and not task.done():
            task.cancel()
            await asyncio.wait({task})
        self.turn += 1  # any audio still in flight for the old turn is now dropped
        await self.send_json({"type": "stop_audio", "turn": self.turn})
        for c in list(self.active_conns):
            self.spawn(self._close_ws(c.ws))

    def build_messages(self):
        hist = [dict(m) for m in self.history[-MAX_HISTORY:]]
        while hist and hist[0]["role"] != "user":
            hist.pop(0)
        if SYSTEM_AS_USER:
            hist[0]["content"] = self.system_prompt + "\n\n" + hist[0]["content"]
            return hist
        return [{"role": "system", "content": self.system_prompt}] + hist

    async def llm_stream(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "temperature": LLM_TEMPERATURE,
            "top_p": 0.95,
            "max_tokens": LLM_MAX_TOKENS,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        headers = {"Authorization": f"Bearer {VLLM_API_KEY}"}
        head, think_buf, in_think, decided = "", "", False, False
        async with self.http.stream("POST", f"{VLLM_URL}/chat/completions", json=payload, headers=headers) as r:
            if r.status_code != 200:
                body = (await r.aread()).decode(errors="replace")[:500]
                raise RuntimeError(f"vLLM HTTP {r.status_code}: {body}")
            async for line in r.aiter_lines():
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                delta = json.loads(chunk)["choices"][0].get("delta", {}).get("content")
                if not delta:
                    continue
                # Skip a <think>...</think> block if the model emits one.
                if not decided:
                    head += delta
                    s = head.lstrip()
                    if len(s) < 7 and "<think>".startswith(s):
                        continue  # not sure yet whether this is a <think> block
                    decided = True
                    in_think = s.startswith("<think>")
                    delta = head
                if in_think:
                    think_buf += delta
                    if "</think>" not in think_buf:
                        continue
                    in_think = False
                    delta = think_buf.split("</think>", 1)[1]
                if delta:
                    yield delta

    async def run_turn(self, turn: int):
        t = self.timing[turn]
        conn_task = asyncio.create_task(self.take_tts(turn))
        chunker, spoken, pending, cancelled = Chunker(), [], [], False
        await self.send_json({"type": "assistant_start", "turn": turn})

        async def send_now(text: str):
            if await self.speak(conn_task, text, turn):
                spoken.append(text)

        async def send_pending():
            if pending:
                text = " ".join(pending)
                pending.clear()
                await send_now(text)

        async def queue(piece: str):
            if not TTS_JOIN or not spoken:
                await send_now(piece)  # first words go out immediately: low latency
                return
            pending.append(piece)
            if sum(len(p) for p in pending) >= JOIN_MAX_CHARS:
                await send_pending()

        try:
            async for delta in self.llm_stream(self.build_messages()):
                if t["llm"] is None:
                    t["llm"] = time.perf_counter()
                for piece in chunker.feed(delta):
                    await queue(piece)
            for piece in chunker.flush():
                await queue(piece)
            await send_pending()
            if spoken:
                conn = await conn_task
                await conn.ws.send(json.dumps({"close_socket": True}))
            else:
                await self.send_error("LLM ne khaali jawab diya.")
            await self.send_json({"type": "assistant_end", "turn": turn})
        except asyncio.CancelledError:
            cancelled = True
            raise
        except Exception as e:
            await self.send_error(f"Turn error: {e!r}")
        finally:
            text = " ".join(clean_for_speech(p) for p in spoken).strip()
            if text:
                self.history.append({"role": "assistant", "content": text + ("…" if cancelled else "")})
                log("PRIYA:" if not cancelled else "PRIYA (interrupted):", text)
            if cancelled or not spoken:
                self.spawn(self._discard_conn(conn_task))

    async def speak(self, conn_task, piece: str, turn: int) -> bool:
        text = clean_for_speech(piece)
        t = self.timing.get(turn, {})
        if t.get("filler") and not t.get("deduped"):
            # A filler already played: don't let her start with the same word again.
            t["deduped"] = True
            lead = t["filler"].rstrip("…").split(",")[0].strip()
            if lead and text.startswith(lead) and not text.startswith("["):
                text = text[len(lead):].lstrip(" ,.…")
        if not text:
            return False
        conn = await conn_task
        await conn.ws.send(json.dumps({
            "inputs": [{"text": text + " ", "voice_id": VOICE_ID}],
            "flush": True,  # generate this sentence now instead of waiting for more text
        }))
        await self.send_json({"type": "assistant_delta", "turn": turn, "text": text})
        return True

    async def _discard_conn(self, conn_task):
        try:
            conn = await conn_task
        except BaseException:
            return
        await self._close_ws(conn.ws)

    # ---------- text to speech ----------
    async def open_tts(self) -> TTSConn:
        ws = await websockets.connect(
            tts_url(), additional_headers={"xi-api-key": ELEVEN_KEY}, max_size=None, open_timeout=10
        )
        # First message must register the voice; keep_alive means "no audio yet".
        await ws.send(json.dumps({"voices": [VOICE_ID], "voice_settings": tts_settings(), "keep_alive": True}))
        return TTSConn(ws)

    async def take_tts(self, turn: int) -> TTSConn:
        conn = None
        if self.spare:
            task, self.spare = self.spare, None
            try:
                conn = await task
            except Exception as e:
                log("spare TTS connection failed:", repr(e))
            if conn and conn.ws.state is not State.OPEN:
                conn = None
        if conn is None:
            conn = await self.open_tts()
        self.spare = asyncio.create_task(self.open_tts())  # pre-open the next one
        conn.turn = turn
        self.active_conns.add(conn)
        self.spawn(self.tts_recv(conn))
        return conn

    async def tts_recv(self, conn: TTSConn):
        try:
            async for raw in conn.ws:
                if isinstance(raw, bytes):
                    continue
                data = json.loads(raw)
                audio = data.get("audio")
                if audio:
                    pcm = conn.leftover + base64.b64decode(audio)
                    conn.leftover = pcm[-1:] if len(pcm) % 2 else b""
                    pcm = pcm[: len(pcm) - len(conn.leftover)]
                    if conn.turn == self.turn and pcm:
                        self.mark_first_audio(conn.turn)
                        await self.send_audio(conn.turn, pcm)
                elif data.get("is_final"):
                    break
                elif data.get("error") or data.get("message"):
                    await self.send_error(f"TTS: {data.get('message') or data.get('error')} (code {data.get('code')})")
        except websockets.ConnectionClosed as e:
            if e.rcvd and e.rcvd.code not in (1000, 1001) and conn.turn == self.turn:
                await self.send_error(f"TTS connection band: {e}")
        finally:
            self.active_conns.discard(conn)
            await self._close_ws(conn.ws)

    def mark_first_audio(self, turn: int):
        t = self.timing.get(turn)
        if not t or t["audio"] is not None:
            return
        t["audio"] = time.perf_counter()
        llm_ms = round((t["llm"] - t["t0"]) * 1000) if t["llm"] else None
        audio_ms = round((t["audio"] - t["t0"]) * 1000)
        log(f"latency turn {turn}: LLM first token {llm_ms} ms, first audio {audio_ms} ms")
        self.spawn(self.send_json({
            "type": "stats", "turn": turn, "llm_ms": llm_ms, "audio_ms": audio_ms, "filler": t["filler"],
        }))

    async def keepalive_loop(self):
        while True:
            await asyncio.sleep(KEEPALIVE_SECS)
            spare = self.spare
            if spare and spare.done() and not spare.cancelled() and not spare.exception():
                conn = spare.result()
                if conn.ws.state is State.OPEN:
                    try:
                        await conn.ws.send(json.dumps({"keep_alive": True}))
                    except Exception:
                        pass
                else:
                    self.spare = asyncio.create_task(self.open_tts())


app = FastAPI()


app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


@app.get("/")
async def index():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    log("browser connected")
    session = Session(ws)
    try:
        await session.run()
    finally:
        await session.close()


if __name__ == "__main__":
    print(f"\n  Open http://localhost:{PORT} in Chrome\n")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning")
