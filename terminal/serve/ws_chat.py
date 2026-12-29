"""serve/ws_chat.py — 通用 WS chat 端点（档2：MiniSkydive 的低延迟传输层）。

与 ws_session.py（持续会话）不同：本端点不做会话政策，只做「请求/响应 + 带内 cancel」
+ 与 HTTP `/v1/chat/completions` 对齐的结构化输出与 usage；上下文由客户端管理。

帧协议 client→serve:
  {type:"gen", rid, messages, max_tokens, reasoning_effort, temperature,
   response_format?, enable_thinking?, chat_template_kwargs?, session_id?, turn_id?}
  {type:"cancel", rid}
  binary frame: b"SDIMG1" + sha256(image bytes)[32] + mime_code[1] (1=jpeg,2=png) + raw image bytes
    (per-connection content-addressed image cache; gen messages reference `sdimg://<sha256>`)
serve→client:
  {type:"token", rid, kind:"content"|"reasoning", text}
  {type:"done", rid, finish, usage{...}, cancelled, engine_stopped, images{refs,inline}}
  {type:"error", rid, text, code?, missing_keys?}
  {type:"state", state:"CANCEL_ACK", rid, found}
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import threading
import time
import traceback
from collections import OrderedDict

import websockets

_IMG_MAGIC = b"SDIMG1"
_IMG_CACHE_MAX = 128

def _ingest_image_frame(cache: OrderedDict, raw: bytes) -> tuple[str | None, str | None]:
    """Store one binary image upload; key = sha256(raw bytes), value = exact data URL for the engine."""
    if len(raw) < 39 or raw[:6] != _IMG_MAGIC:
        return None, "bad magic or short frame"
    digest, code, payload = raw[6:38], raw[38], raw[39:]
    if not payload:
        return None, "empty image"
    if hashlib.sha256(payload).digest() != digest:
        return None, "sha256 mismatch"
    mime = {1: "image/jpeg", 2: "image/png"}.get(code)
    if mime is None:
        return None, f"unknown mime code {code}"
    key = digest.hex()
    cache[key] = f"data:{mime};base64," + base64.b64encode(payload).decode("ascii")
    cache.move_to_end(key)
    while len(cache) > _IMG_CACHE_MAX:
        cache.popitem(last=False)
    return key, None


def _resolve_image_refs(messages: list, cache: OrderedDict) -> tuple[list | None, list[str], int, int]:
    """Expand `sdimg://<key>` references back to exact data URLs before prepare() (100% identical prompt)."""
    out: list = []
    missing: list[str] = []
    refs = 0
    inline = 0
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            out.append(msg)
            continue
        parts: list = []
        changed = False
        for part in content:
            if isinstance(part, dict) and part.get("type") == "image_url":
                iu = part.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else None
                if isinstance(url, str) and url.startswith("sdimg://"):
                    key = url[len("sdimg://"):]
                    expanded = cache.get(key)
                    if expanded is None:
                        missing.append(key)
                        parts.append(part)
                        continue
                    cache.move_to_end(key)
                    parts.append({"type": "image_url", "image_url": {"url": expanded}})
                    refs += 1
                    changed = True
                    continue
                if isinstance(url, str) and url.startswith("data:image/"):
                    inline += 1
            parts.append(part)
        out.append({**msg, "content": parts} if changed else msg)
    if missing:
        return None, missing, refs, inline
    return out, missing, refs, inline

try:  # running inside ECS serve package
    from serve.structured import StructuredOutputError, prepare_format, validated_json
except Exception:  # pragma: no cover - standalone / unit tests patch these
    StructuredOutputError = RuntimeError  # type: ignore[assignment,misc]
    prepare_format = None  # type: ignore[assignment]
    validated_json = None  # type: ignore[assignment]

try:  # ECS serve package: OpenAI messages (incl. image_url) -> template messages + kwargs
    from serve.frontend import openai_to_messages
except Exception:  # pragma: no cover - standalone / unit tests fall back to raw messages
    openai_to_messages = None  # type: ignore[assignment]


def _usage_dict(prompt_tokens: int, done_payload: dict | None) -> dict:
    dp = done_payload if isinstance(done_payload, dict) else {}
    pt = int(dp.get("prompt_tokens") or prompt_tokens or 0)
    ct = int(dp.get("completion_tokens") or 0)
    return {
        "prompt_tokens": pt,
        "completion_tokens": ct,
        "total_tokens": pt + ct,
        "prompt_tokens_details": {"cached_tokens": int(dp.get("reused") or 0)},
        "completion_tokens_details": {"reasoning_tokens": int(dp.get("reasoning_tokens") or 0)},
    }


def _run_gen(svc, rid, msg, out, loop):
    """Worker thread: prepare + run one generation, push frames thread-safely."""
    ev = threading.Event()
    ev._strata_key = getattr(svc, "api_key", None)
    out.register(rid, ev)
    t0 = time.monotonic()
    tag = " ".join(f"{k}={msg.get(k)}" for k in ("session_id", "turn_id") if msg.get(k))
    try:
        raw_messages = list(msg.get("messages") or [])
        messages = raw_messages
        tools = None
        effort = msg.get("reasoning_effort") or "off"
        max_new = int(msg.get("max_tokens") or 768)
        temp = msg.get("temperature")
        sampling = {} if temp is None else {"temperature": float(temp)}

        kw: dict = {"reasoning_effort": effort}
        if isinstance(msg.get("enable_thinking"), bool):
            kw["enable_thinking"] = msg["enable_thinking"]
        if isinstance(msg.get("chat_template_kwargs"), dict):
            kw.update(msg["chat_template_kwargs"])

        # Same conversion as HTTP /v1/chat/completions: required for vision (image_url -> image source),
        # tool definitions and template kwargs. Without it svc.prepare() silently ignores OpenAI image parts.
        if openai_to_messages is not None:
            req = {**msg, "messages": raw_messages}
            if isinstance(msg.get("enable_thinking"), bool):
                ctk = dict(msg.get("chat_template_kwargs") or {}) if isinstance(msg.get("chat_template_kwargs"), dict) else {}
                ctk.setdefault("enable_thinking", msg["enable_thinking"])
                req["chat_template_kwargs"] = ctk
            messages, tools, oai_kw = openai_to_messages(req)
            if isinstance(oai_kw, dict):
                kw = {**kw, **oai_kw}

        validator = None
        if msg.get("response_format") is not None:
            if prepare_format is None:
                raise ValueError("response_format is not supported by this serve build")
            messages, validator = prepare_format(msg["response_format"], messages, with_tools=bool(tools))

        ids, thinking, max_new = svc.prepare(
            messages, tools, kw, max_new=max_new, cancel=ev)
        prompt_tokens = len(ids)
        done_payload: dict | None = None
        got_done = False
        buffered: list[tuple[str, str]] | None = [] if validator is not None else None
        content_parts: list[str] = []

        for item in svc.run(ids, thinking, None, max_new, sampling, ev):
            if ev.is_set():
                break
            kind, payload = item
            if kind == "event":
                text = getattr(payload, "text", "") or ""
                if text:
                    k = getattr(payload, "kind", "content")
                    if k == "content":
                        content_parts.append(text)
                    if buffered is not None:
                        buffered.append((k, text))
                    else:
                        out.put({"type": "token", "rid": rid, "kind": k, "text": text})
            elif kind == "done":
                got_done = True
                if isinstance(payload, dict):
                    done_payload = payload

        cancelled = ev.is_set()
        if validator is not None and not cancelled:
            try:
                canonical = validated_json(
                    "".join(content_parts), validator,
                    (done_payload or {}).get("finish") or ("stop" if got_done else "cancel"),
                )
            except StructuredOutputError as exc:  # type: ignore[misc]
                out.put({"type": "error", "rid": rid, "text": f"structured_output_failed: {str(exc)[:240]}"})
                print(f"[ws-chat] rid={rid[:8]} structured_output_failed: {str(exc)[:160]} {tag}", flush=True)
                return
            for k, text in buffered or []:
                if k != "content":
                    out.put({"type": "token", "rid": rid, "kind": k, "text": text})
            if canonical:
                out.put({"type": "token", "rid": rid, "kind": "content", "text": canonical})
        elif buffered is not None:
            # validated structured streams are dropped as a whole on cancel (never emit partial JSON)
            buffered = None

        finish = (done_payload or {}).get("finish")
        fin_out = "cancel" if cancelled else (finish or ("stop" if got_done else "error"))
        usage = _usage_dict(prompt_tokens, done_payload)
        img_refs = int(msg.get("_image_refs") or 0)
        img_inline = int(msg.get("_image_inline") or 0)
        vision = getattr(svc, "vision", None)
        vision_stats = {
            "cache_hits": int(getattr(vision, "cache_hits", 0) or 0),
            "cache_misses": int(getattr(vision, "cache_misses", 0) or 0),
        }
        print(f"[ws-chat] rid={rid[:8]} finish={fin_out} cancelled={cancelled} "
              f"prompt={usage['prompt_tokens']} reused={usage['prompt_tokens_details']['cached_tokens']} "
              f"completion={usage['completion_tokens']} elapsed_ms={round((time.monotonic() - t0) * 1000)} "
              f"img_refs={img_refs} img_inline={img_inline} "
              f"vision_hits={vision_stats['cache_hits']} vision_misses={vision_stats['cache_misses']} {tag}", flush=True)
        out.put({"type": "done", "rid": rid, "finish": fin_out, "usage": usage,
                 "cancelled": cancelled, "engine_stopped": True,
                 "images": {"refs": img_refs, "inline": img_inline},
                 "vision": vision_stats})
    except Exception as e:  # noqa: BLE001
        out.put({"type": "error", "rid": rid, "text": str(e)[:300]})
        traceback.print_exc()
    finally:
        out.unregister(rid)


class _Out:
    def __init__(self, loop, q):
        self.loop = loop
        self.q = q
        self.events = {}
        self.lock = threading.Lock()

    def put(self, frame):
        self.loop.call_soon_threadsafe(self.q.put_nowait, frame)

    def register(self, rid, ev):
        with self.lock:
            self.events[rid] = ev

    def unregister(self, rid):
        with self.lock:
            self.events.pop(rid, None)

    def cancel(self, rid):
        with self.lock:
            ev = self.events.get(rid)
        if ev is not None:
            ev.set()
            return True
        return False


async def _handle(ws, svc):
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    out = _Out(loop, q)
    stop = asyncio.Event()
    image_cache: OrderedDict = OrderedDict()

    async def pump():
        while not stop.is_set():
            frame = await q.get()
            await ws.send(json.dumps(frame, ensure_ascii=False))

    pumper = asyncio.create_task(pump())
    try:
        async for raw in ws:
            if isinstance(raw, (bytes, bytearray)):
                key, err = _ingest_image_frame(image_cache, bytes(raw))
                if err:
                    print(f"[ws-chat-image] dropped binary frame: {err}", flush=True)
                continue
            try:
                msg = json.loads(raw)
            except Exception:
                continue
            t = msg.get("type")
            if t == "gen":
                rid = msg.get("rid") or ""
                resolved, missing, refs, inline = _resolve_image_refs(list(msg.get("messages") or []), image_cache)
                if missing:
                    out.put({"type": "error", "rid": rid,
                             "text": f"missing_images: {len(missing)} cached image(s) not found",
                             "code": "missing_images", "missing_keys": missing})
                    print(f"[ws-chat-image] rid={rid[:8]} missing={len(missing)} cache={len(image_cache)}", flush=True)
                    continue
                if refs or inline:
                    msg = {**msg, "messages": resolved, "_image_refs": refs, "_image_inline": inline}
                    print(f"[ws-chat-image] rid={rid[:8]} refs={refs} inline={inline} total={refs + inline} cache={len(image_cache)}", flush=True)
                threading.Thread(target=_run_gen, args=(svc, rid, msg, out, loop),
                                 daemon=True).start()
            elif t == "cancel":
                ok = out.cancel(msg.get("rid") or "")
                out.put({"type": "state", "state": "CANCEL_ACK",
                         "rid": msg.get("rid"), "found": ok})
    except websockets.ConnectionClosed:
        pass
    finally:
        stop.set()
        pumper.cancel()


def start_ws_chat(svc, port: int):
    """独立线程跑 asyncio WS server；与 HTTP 同进程共享 svc/engine。"""
    def run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def main():
            async with websockets.serve(lambda ws: _handle(ws, svc), "0.0.0.0", port,
                                        max_size=64 * 1024 * 1024):
                print(f"[strata-ws-chat] request/response WS on :{port}", flush=True)
                await asyncio.Future()
        loop.run_until_complete(main())
    threading.Thread(target=run, daemon=True, name="strata-ws-chat").start()
