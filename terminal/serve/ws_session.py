"""serve/ws_session.py — stateful WS Session Manager（P1-1/P1-2: 增量上下文 + Pause/Resume/Append）。

在 `ws_chat`（请求/响应 + 带内 cancel + 结构化输出 + 二进制图片缓存）之上增加
**服务端会话状态**（按 `session_id`，LRU+TTL，跨连接存活，版本化）：

- `session_open` / `session_info`：创建/查询会话（version、messages、paused）；
- `append`：只上传增量 messages（需匹配 `base_version`，否则 `version_conflict`）；
- `sync`：全量同步（重连恢复 / 前缀分叉时）；
- `gen`：复用会话上下文生成；可带 `append` / `sync` / 无操作；返回 `session` 版本；
- `pause`：窗口边界停引擎（保留 partial），`done finish="pause" paused=true engine_stopped=true`；
- `resume`：同一 rid 继续（有 partial 时走 `continue_final_message`，否则重跑同一请求）；
- `cancel`：丢弃 partial/在途生成；`session_close` 释放会话。

帧协议 client→serve:
  {type:"session_open"|"session_info", session_id}
  {type:"append", session_id, base_version?, messages:[...]}
  {type:"sync", session_id, messages:[...]}
  {type:"gen", rid, session_id?, base_version?, append?, sync?, messages?,
   max_tokens?, reasoning_effort?, temperature?, response_format?, enable_thinking?,
   chat_template_kwargs?, stream?, turn_id?, trace_id?}
  {type:"pause", rid}
  {type:"resume", rid}
  {type:"cancel", rid}
  {type:"session_close", session_id}
  binary frame: b"SDIMG1" + sha256(raw)[32] + mime_code[1] + raw image bytes （同 ws_chat）
serve→client:
  {type:"token", rid, kind:"content"|"reasoning", text, resumed?}
  {type:"done", rid, finish, cancelled, paused, resumed, engine_stopped, usage{...},
   session{version, messages, appended?, trimmed?}, paused_chars?, images?, vision?}
  {type:"error", rid, text, code?, missing_keys?, session_version?}
  {type:"state", state:"SESSION_OPEN"|"SESSION_INFO"|"APPEND_ACK"|"SYNC_ACK"|
   "PAUSE_ACK"|"RESUME_ACK"|"CANCEL_ACK"|"SESSION_CLOSED", ...}
"""
from __future__ import annotations

import asyncio
import json
import os
import threading
import time
import traceback
import uuid
from collections import OrderedDict

import websockets

try:  # running inside ECS serve package
    from serve.ws_chat import (
        _IMG_CACHE_MAX,
        _IMG_MAGIC,
        _ingest_image_frame,
        _resolve_image_refs,
        _usage_dict,
    )
except Exception:  # pragma: no cover - standalone / unit tests
    try:
        from ws_chat import (  # type: ignore[no-redef]
            _IMG_CACHE_MAX,
            _IMG_MAGIC,
            _ingest_image_frame,
            _resolve_image_refs,
            _usage_dict,
        )
    except Exception:  # last-resort tiny copies (tests always provide ws_chat)
        _IMG_CACHE_MAX = 128

        def _ingest_image_frame(cache, raw):
            return None, "ws_chat unavailable"

        def _resolve_image_refs(messages, cache):
            return messages, [], 0, 0

        def _usage_dict(prompt_tokens, done_payload):
            return {"prompt_tokens": int(prompt_tokens or 0), "completion_tokens": 0, "total_tokens": int(prompt_tokens or 0)}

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


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except Exception:  # noqa: BLE001
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except Exception:  # noqa: BLE001
        return default


class _Session:
    """One conversation: append-only OpenAI messages + version + active/paused generation."""

    def __init__(self, session_id: str):
        self.sid = session_id
        self.cond = threading.Condition(threading.Lock())
        self.messages: list[dict] = []
        self.version = 0
        self.created_at = time.time()
        self.updated_at = time.time()
        self.active: dict | None = None
        self.paused: dict | None = None
        self.gen_count = 0
        self.pause_count = 0
        self.resume_count = 0
        self.trimmed_total = 0
        self.appended_total = 0

    def info_locked(self) -> dict:
        return {
            "session_id": self.sid,
            "exists": True,
            "version": self.version,
            "messages": len(self.messages),
            "paused": self.paused is not None,
            "active": self.active is not None,
            "generations": self.gen_count,
            "appended_total": self.appended_total,
            "trimmed_total": self.trimmed_total,
        }


class _Registry:
    """LRU + TTL session registry shared by every WS connection in this process."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.items: OrderedDict[str, _Session] = OrderedDict()
        self.max_sessions = _env_int("SKYDIVE_SESSION_MAX_SESSIONS", 64)
        self.ttl_s = _env_float("SKYDIVE_SESSION_TTL_S", 1800.0)
        self.max_messages = _env_int("SKYDIVE_SESSION_MAX_MESSAGES", 256)

    def _gc_locked(self) -> None:
        now = time.time()
        dead = [sid for sid, s in self.items.items()
                if now - s.updated_at > self.ttl_s and s.active is None and s.paused is None]
        for sid in dead:
            self.items.pop(sid, None)

    def get(self, sid: str) -> _Session | None:
        with self.lock:
            self._gc_locked()
            s = self.items.get(sid)
            if s is not None:
                self.items.move_to_end(sid)
            return s

    def get_or_create(self, sid: str) -> tuple[_Session, bool]:
        with self.lock:
            self._gc_locked()
            s = self.items.get(sid)
            if s is not None:
                self.items.move_to_end(sid)
                return s, False
            while len(self.items) >= self.max_sessions:
                evicted = False
                for key in list(self.items):
                    if self.items[key].active is None and self.items[key].paused is None:
                        self.items.pop(key, None)
                        evicted = True
                        break
                if not evicted:
                    break
            s = _Session(sid)
            self.items[sid] = s
            return s, True

    def drop(self, sid: str) -> bool:
        with self.lock:
            return self.items.pop(sid, None) is not None

    def count(self) -> int:
        with self.lock:
            return len(self.items)


REGISTRY = _Registry()


def reset_registry() -> None:
    """Test helper: fresh registry (re-reads env limits)."""
    global REGISTRY
    REGISTRY = _Registry()


def _trim_locked(state: _Session, max_messages: int) -> int:
    if not max_messages or len(state.messages) <= max_messages:
        return 0
    drop = len(state.messages) - max_messages
    idx = 0
    while idx < len(state.messages) and isinstance(state.messages[idx], dict) \
            and state.messages[idx].get("role") == "system":
        idx += 1
    # never drop the leading system message(s); never empty the session
    drop = min(drop, max(0, len(state.messages) - idx - 1))
    if drop <= 0:
        return 0
    del state.messages[idx:idx + drop]
    return drop


def _resolve_incoming(messages: list, image_cache: OrderedDict | None) -> tuple[list | None, list[str], int, int]:
    cache = image_cache if image_cache is not None else OrderedDict()
    resolved, missing, refs, inline = _resolve_image_refs(list(messages or []), cache)
    return resolved, missing, refs, inline


def _error(rid: str, text: str, code: str, **extra) -> dict:
    return {"type": "error", "rid": rid, "text": text, "code": code, **extra}


def _apply_context_op(state: _Session, msg: dict, image_cache: OrderedDict | None, *, op: str) -> tuple[bool, dict]:
    """Apply `append` or `sync` to a session. Returns (ok, info_or_error_frame)."""
    rid = str(msg.get("rid") or "")
    raw = msg.get("messages")
    if not isinstance(raw, list):
        return False, _error(rid, "messages must be a list", "bad_request")
    resolved, missing, refs, inline = _resolve_incoming(raw, image_cache)
    if missing:
        return False, _error(
            rid, f"missing_images: {len(missing)} cached image(s) not found", "missing_images",
            missing_keys=missing,
        )
    with state.cond:
        if op == "append":
            base = msg.get("base_version")
            if base is not None and int(base) != state.version:
                return False, _error(
                    rid,
                    f"session version conflict: base={base} server={state.version}",
                    "version_conflict",
                    session_version=state.version,
                    messages=len(state.messages),
                )
            state.messages.extend(resolved or [])
            appended = len(resolved or [])
        else:
            state.messages = list(resolved or [])
            appended = len(resolved or [])
        trimmed = _trim_locked(state, REGISTRY.max_messages)
        state.version += 1
        state.appended_total += appended
        state.trimmed_total += trimmed
        state.updated_at = time.time()
        # a context op supersedes any paused continuation and stops an in-flight generation
        old_paused = state.paused
        state.paused = None
        act = state.active
        if act is not None:
            act["cancel_intent"] = True
            act["ev"].set()
        info = {
            "session_id": state.sid,
            "version": state.version,
            "messages": len(state.messages),
            "appended": appended,
            "trimmed": trimmed,
            "refs": refs,
            "inline": inline,
        }
    if old_paused is not None:
        _drop_paused_index(old_paused.get("rid"))
    return True, info


# paused rid -> _Session (so cancel can find a paused continuation after its worker ended)
_PAUSED_LOCK = threading.Lock()
_PAUSED: dict[str, _Session] = {}


def _add_paused_index(rid: str, state: _Session) -> None:
    with _PAUSED_LOCK:
        _PAUSED[rid] = state
        while len(_PAUSED) > 256:
            _PAUSED.pop(next(iter(_PAUSED)), None)


def _drop_paused_index(rid: str | None) -> None:
    if not rid:
        return
    with _PAUSED_LOCK:
        _PAUSED.pop(rid, None)


class _SessionOut:
    """Thread-safe outbound queue + in-flight event registry for one WS connection."""

    def __init__(self, loop, q):
        self.loop = loop
        self.q = q
        self.lock = threading.Lock()
        self.events: dict[str, dict] = {}

    def put(self, frame: dict) -> None:
        if self.loop is None:
            try:
                self.q.put_nowait(frame)
            except Exception:  # noqa: BLE001
                pass
        else:
            self.loop.call_soon_threadsafe(self.q.put_nowait, frame)

    def register(self, rid: str, ev: threading.Event, state: _Session | None = None) -> None:
        with self.lock:
            self.events[rid] = {"ev": ev, "state": state}

    def unregister(self, rid: str) -> None:
        with self.lock:
            self.events.pop(rid, None)

    def cancel(self, rid: str) -> tuple[bool, str | None]:
        """Signal cancel: active gen -> engine stops later (done cancelled); paused gen -> done now."""
        with self.lock:
            entry = self.events.get(rid)
        if entry is not None:
            ev = entry["ev"]
            state = entry.get("state")
            if state is not None:
                with state.cond:
                    if state.active is not None and state.active.get("rid") == rid:
                        state.active["cancel_intent"] = True
                        state.active["paused_intent"] = False
            ev.set()
            return True, "active"
        with _PAUSED_LOCK:
            state = _PAUSED.pop(rid, None)
        if state is not None:
            paused_rec = None
            with state.cond:
                if state.paused is not None and state.paused.get("rid") == rid:
                    paused_rec = state.paused
                    state.paused = None
            if paused_rec is not None:
                usage = paused_rec.get("usage") or _usage_dict(0, None)
                self.put({
                    "type": "done", "rid": rid, "finish": "cancel", "cancelled": True,
                    "paused": False, "resumed": False, "engine_stopped": True,
                    "usage": usage,
                    "session": {"version": state.version, "messages": len(state.messages)},
                })
            return True, "paused"
        return False, None

    def pause(self, rid: str) -> tuple[bool, str | None]:
        """Request pause: active gen stops at the next engine window and keeps partial text."""
        with self.lock:
            entry = self.events.get(rid)
        if entry is not None:
            ev = entry["ev"]
            state = entry.get("state")
            if state is not None:
                with state.cond:
                    if state.active is not None and state.active.get("rid") == rid:
                        state.active["paused_intent"] = True
                        state.active["cancel_intent"] = False
            ev.set()
            return True, "active"
        with _PAUSED_LOCK:
            if rid in _PAUSED:
                return True, "paused"
        return False, None


class _DirectOut:
    """Synchronous out collector used by unit tests (no asyncio loop)."""

    def __init__(self):
        self.frames: list[dict] = []
        self.events: dict[str, dict] = {}
        self.lock = threading.Lock()

    def put(self, frame: dict) -> None:
        self.frames.append(frame)

    def register(self, rid: str, ev: threading.Event, state: _Session | None = None) -> None:
        with self.lock:
            self.events[rid] = {"ev": ev, "state": state}

    def unregister(self, rid: str) -> None:
        with self.lock:
            self.events.pop(rid, None)

    def cancel(self, rid: str) -> tuple[bool, str | None]:
        with self.lock:
            entry = self.events.get(rid)
        if entry is not None:
            entry["ev"].set()
            state = entry.get("state")
            if state is not None:
                with state.cond:
                    if state.active is not None and state.active.get("rid") == rid:
                        state.active["cancel_intent"] = True
                        state.active["paused_intent"] = False
            return True, "active"
        with _PAUSED_LOCK:
            state = _PAUSED.pop(rid, None)
        if state is not None:
            with state.cond:
                rec = state.paused if state.paused and state.paused.get("rid") == rid else None
                state.paused = None
            if rec is not None:
                self.put({"type": "done", "rid": rid, "finish": "cancel", "cancelled": True, "paused": False,
                          "resumed": False, "engine_stopped": True, "usage": rec.get("usage") or _usage_dict(0, None),
                          "session": {"version": state.version, "messages": len(state.messages)}})
            return True, "paused"
        return False, None

    def pause(self, rid: str) -> tuple[bool, str | None]:
        with self.lock:
            entry = self.events.get(rid)
        if entry is not None:
            entry["ev"].set()
            state = entry.get("state")
            if state is not None:
                with state.cond:
                    if state.active is not None and state.active.get("rid") == rid:
                        state.active["paused_intent"] = True
                        state.active["cancel_intent"] = False
            return True, "active"
        with _PAUSED_LOCK:
            if rid in _PAUSED:
                return True, "paused"
        return False, None


def _build_request_messages(msg: dict, active_messages: list, *, resuming: bool, partial_text: str = "") -> tuple[list, bool]:
    """Return (messages_for_prepare, continue_final_message)."""
    if resuming and partial_text:
        msgs = list(active_messages) + [{"role": "assistant", "content": partial_text}]
        return msgs, True
    return list(active_messages), bool(msg.get("continue_final_message"))


def _run_session_gen(
    svc,
    rid: str,
    msg: dict,
    out,
    loop,
    image_cache: OrderedDict | None,
    *,
    resume_state: _Session | None = None,
    resume_record: dict | None = None,
    ev: threading.Event | None = None,
) -> None:
    """Worker thread: prepare + run one session generation (or resume a paused one)."""
    state: _Session | None = resume_state
    resuming = bool(resume_record)
    base_msg: dict = dict(resume_record.get("msg") or {}) if resuming else dict(msg)
    ev = ev or threading.Event()
    ev._strata_key = getattr(svc, "api_key", None)
    out.register(rid, ev, state)
    t0 = time.monotonic()
    tag = " ".join(f"{k}={base_msg.get(k)}" for k in ("session_id", "turn_id") if base_msg.get(k))
    applied = {"appended": 0, "synced": False, "trimmed": 0, "refs": 0, "inline": 0}
    active_messages: list = []
    prompt_tokens = 0
    try:
        # ---- (1) context resolution / apply (atomic with reserving active slot) ----
        if resuming:
            assert state is not None
            with state.cond:
                while state.active is not None and state.active.get("rid") != rid:
                    prev = state.active
                    prev["ev"].set()
                    prev["cancel_intent"] = True
                    if not state.cond.wait(timeout=2.5):
                        break
                active_messages = list(state.messages)
                state.active = {"rid": rid, "ev": ev, "paused_intent": False, "cancel_intent": False, "resumed": True}
        else:
            sid = str(base_msg.get("session_id") or "")
            if sid:
                state = REGISTRY.get(sid)
                need_sync = "sync" in base_msg or ("messages" in base_msg and "append" not in base_msg)
                if state is None:
                    if not need_sync:
                        out.put(_error(rid, f"unknown session: {sid}", "unknown_session", session_id=sid))
                        return
                    state, _created = REGISTRY.get_or_create(sid)
                out.register(rid, ev, state)
                # First, if this frame carries a context op, apply it. For append/sync, resolve images first.
                if "sync" in base_msg or ("messages" in base_msg and "append" not in base_msg):
                    op_msg = {**base_msg, "messages": base_msg.get("sync", base_msg.get("messages"))}
                    ok, info = _apply_context_op(state, op_msg, image_cache, op="sync")
                    if not ok:
                        info.setdefault("session_version", None)
                        out.put(info)
                        return
                    applied["synced"] = True
                    applied["appended"] = info.get("appended", 0)
                    applied["trimmed"] = info.get("trimmed", 0)
                    applied["refs"] = info.get("refs", 0)
                    applied["inline"] = info.get("inline", 0)
                elif "append" in base_msg:
                    op_msg = {**base_msg, "messages": base_msg.get("append")}
                    ok, info = _apply_context_op(state, op_msg, image_cache, op="append")
                    if not ok:
                        info.setdefault("session_version", None)
                        out.put(info)
                        return
                    applied["appended"] = info.get("appended", 0)
                    applied["trimmed"] = info.get("trimmed", 0)
                    applied["refs"] = info.get("refs", 0)
                    applied["inline"] = info.get("inline", 0)
                with state.cond:
                    # wait for any previous generation on this session to stop (cancel it first)
                    deadline = time.monotonic() + 2.5
                    while state.active is not None and state.active.get("rid") != rid:
                        prev = state.active
                        prev["cancel_intent"] = True
                        prev["ev"].set()
                        remaining = deadline - time.monotonic()
                        if remaining <= 0 or not state.cond.wait(timeout=remaining):
                            break
                    has_op = "sync" in base_msg or "append" in base_msg or "messages" in base_msg
                    bv = base_msg.get("base_version")
                    if not has_op and bv is not None and int(bv) != state.version:
                        out.put(_error(
                            rid, f"session version conflict: base={bv} server={state.version}",
                            "version_conflict", session_version=state.version, messages=len(state.messages),
                        ))
                        return
                    if state.paused is not None:
                        old = state.paused
                        state.paused = None
                        _drop_paused_index(old.get("rid"))
                    active_messages = list(state.messages)
                    state.active = {"rid": rid, "ev": ev, "paused_intent": False, "cancel_intent": False}
                    state.updated_at = time.time()
                    if not active_messages:
                        state.active = None
                        state.cond.notify_all()
                        out.put(_error(rid, "empty session context", "empty_session", session_id=state.sid))
                        return
                    state.gen_count += 1
            else:
                # stateless fallback: use messages from the frame itself
                resolved, missing, refs, inline = _resolve_incoming(base_msg.get("messages") or [], image_cache)
                if missing:
                    out.put(_error(rid, f"missing_images: {len(missing)} cached image(s) not found",
                                   "missing_images", missing_keys=missing))
                    return
                active_messages = list(resolved or [])
                applied["appended"] = len(active_messages)
                applied["refs"] = refs
                applied["inline"] = inline

        # ---- (2) render + prepare (same OpenAI->template conversion as ws_chat) ----
        partial_text = str((resume_record or {}).get("partial_text") or "")
        req_messages, continue_flag = _build_request_messages(
            base_msg, active_messages, resuming=resuming, partial_text=partial_text,
        )
        tools = None
        effort = base_msg.get("reasoning_effort") or "off"
        max_new = int(base_msg.get("max_tokens") or 768)
        temp = base_msg.get("temperature")
        sampling = {} if temp is None else {"temperature": float(temp)}
        kw: dict = {"reasoning_effort": effort}
        if isinstance(base_msg.get("enable_thinking"), bool):
            kw["enable_thinking"] = base_msg["enable_thinking"]
        if isinstance(base_msg.get("chat_template_kwargs"), dict):
            kw.update(base_msg["chat_template_kwargs"])
        messages = req_messages
        if openai_to_messages is not None:
            req = {**base_msg, "messages": req_messages}
            if continue_flag:
                req["continue_final_message"] = True
            if isinstance(base_msg.get("enable_thinking"), bool):
                ctk = dict(base_msg.get("chat_template_kwargs") or {}) \
                    if isinstance(base_msg.get("chat_template_kwargs"), dict) else {}
                ctk.setdefault("enable_thinking", base_msg["enable_thinking"])
                req["chat_template_kwargs"] = ctk
            messages, tools, oai_kw = openai_to_messages(req)
            if isinstance(oai_kw, dict):
                kw = {**kw, **oai_kw}
        validator = None
        if base_msg.get("response_format") is not None:
            if prepare_format is None:
                raise ValueError("response_format is not supported by this serve build")
            messages, validator = prepare_format(base_msg["response_format"], messages, with_tools=bool(tools))

        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new=max_new, cancel=ev)
        prompt_tokens = len(ids)
        done_payload: dict | None = None
        got_done = False
        buffered: list[tuple[str, str]] | None = [] if validator is not None else None
        content_parts: list[str] = []
        reasoning_parts: list[str] = []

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
                    elif k == "reasoning":
                        reasoning_parts.append(text)
                    if buffered is not None:
                        buffered.append((k, text))
                    else:
                        frame = {"type": "token", "rid": rid, "kind": k, "text": text}
                        if resuming:
                            frame["resumed"] = True
                        out.put(frame)
            elif kind == "done":
                got_done = True
                if isinstance(payload, dict):
                    done_payload = payload

        with (state.cond if state is not None else _NullCtx()) as _:
            if state is not None:
                active_rec = state.active or {}
                paused_intent = bool(active_rec.get("paused_intent")) and active_rec.get("rid") == rid
                cancel_intent = bool(active_rec.get("cancel_intent")) and active_rec.get("rid") == rid
            else:
                paused_intent = False
                cancel_intent = False

        paused = ev.is_set() and paused_intent and not cancel_intent
        cancelled = ev.is_set() and not paused

        if validator is not None and not cancelled and not paused:
            try:
                canonical = validated_json(
                    "".join(content_parts), validator,
                    (done_payload or {}).get("finish") or ("stop" if got_done else "cancel"),
                )
            except StructuredOutputError as exc:  # type: ignore[misc]
                out.put(_error(rid, f"structured_output_failed: {str(exc)[:240]}", "structured_output_failed"))
                print(f"[ws-session] rid={rid[:8]} structured_output_failed: {str(exc)[:160]} {tag}", flush=True)
                return
            for k, text in buffered or []:
                if k != "content":
                    frame = {"type": "token", "rid": rid, "kind": k, "text": text}
                    if resuming:
                        frame["resumed"] = True
                    out.put(frame)
            if canonical:
                frame = {"type": "token", "rid": rid, "kind": "content", "text": canonical}
                if resuming:
                    frame["resumed"] = True
                out.put(frame)
        elif buffered is not None:
            buffered = None

        finish_raw = (done_payload or {}).get("finish")
        if paused:
            fin_out = "pause"
        elif cancelled:
            fin_out = "cancel"
        else:
            fin_out = finish_raw or ("stop" if got_done else "error")
        usage = _usage_dict(prompt_tokens, done_payload)
        img_refs = int(applied.get("refs") or 0)
        img_inline = int(applied.get("inline") or 0)
        vision = getattr(svc, "vision", None)
        vision_stats = {
            "cache_hits": int(getattr(vision, "cache_hits", 0) or 0),
            "cache_misses": int(getattr(vision, "cache_misses", 0) or 0),
        }
        sess_snapshot: dict = {}
        if state is not None:
            with state.cond:
                sess_snapshot = {
                    "session_id": state.sid,
                    "version": state.version,
                    "messages": len(state.messages),
                }
                if applied.get("appended"):
                    sess_snapshot["appended"] = applied["appended"]
                if applied.get("synced"):
                    sess_snapshot["synced"] = True
                if applied.get("trimmed"):
                    sess_snapshot["trimmed"] = applied["trimmed"]
                if paused:
                    rec = {
                        "rid": rid,
                        "msg": base_msg,
                        "partial_text": "".join(content_parts),
                        "partial_reasoning": "".join(reasoning_parts),
                        "usage": usage,
                        "session_version": state.version,
                        "paused_at": time.time(),
                    }
                    state.paused = rec
                    state.pause_count += 1
                elif resuming:
                    state.resume_count += 1
                if paused:
                    sess_snapshot["paused"] = True
        if paused and state is not None:
            with state.cond:
                rec_copy = dict(state.paused or {})
            _add_paused_index(rid, state)
            sess_snapshot["paused_chars"] = len(rec_copy.get("partial_text") or "")
            delay = round((time.monotonic() - t0) * 1000)
            print(f"[ws-session] rid={rid[:8]} finish=pause paused_chars={sess_snapshot['paused_chars']} "
                  f"prompt={usage.get('prompt_tokens')} reused={usage['prompt_tokens_details']['cached_tokens']} "
                  f"completion={usage.get('completion_tokens')} elapsed_ms={delay} {tag}", flush=True)
        else:
            delay = round((time.monotonic() - t0) * 1000)
            print(f"[ws-session] rid={rid[:8]} finish={fin_out} cancelled={cancelled} resumed={resuming} "
                  f"prompt={usage.get('prompt_tokens')} reused={usage['prompt_tokens_details']['cached_tokens']} "
                  f"completion={usage.get('completion_tokens')} elapsed_ms={delay} "
                  f"appended={applied.get('appended')} synced={applied.get('synced')} "
                  f"msg_count={sess_snapshot.get('messages', len(active_messages))} "
                  f"v={sess_snapshot.get('version')} {tag}", flush=True)
        done_frame = {
            "type": "done", "rid": rid, "finish": fin_out,
            "cancelled": cancelled, "paused": paused, "resumed": resuming,
            "engine_stopped": True, "usage": usage,
            "session": sess_snapshot,
            "images": {"refs": img_refs, "inline": img_inline},
            "vision": vision_stats,
        }
        if paused:
            done_frame["paused_chars"] = len((content_parts and "".join(content_parts)) or "")
        out.put(done_frame)
    except Exception as e:  # noqa: BLE001
        # cancel/pause during prefill raises from prepare()/run(); report a clean pause/cancel done
        with (state.cond if state is not None else _NullCtx()) as _:
            paused_intent = bool(state is not None and state.active and state.active.get("rid") == rid
                                 and state.active.get("paused_intent"))
            cancel_intent = bool(state is not None and state.active and state.active.get("rid") == rid
                                 and state.active.get("cancel_intent"))
        if ev.is_set() and (paused_intent or cancel_intent):
            paused = paused_intent and not cancel_intent
            usage = _usage_dict(prompt_tokens, None)
            sess_snapshot = {}
            if state is not None:
                with state.cond:
                    sess_snapshot = {"session_id": state.sid, "version": state.version, "messages": len(state.messages)}
                    if paused:
                        state.paused = {
                            "rid": rid, "msg": base_msg, "partial_text": "",
                            "partial_reasoning": "", "usage": usage,
                            "session_version": state.version, "paused_at": time.time(),
                            "phase": "prefill",
                        }
                        state.pause_count += 1
                        sess_snapshot["paused"] = True
                        sess_snapshot["paused_chars"] = 0
            if paused and state is not None:
                _add_paused_index(rid, state)
            out.put({"type": "done", "rid": rid, "finish": "pause" if paused else "cancel",
                     "cancelled": not paused, "paused": paused, "resumed": resuming,
                     "engine_stopped": True, "usage": usage, "session": sess_snapshot,
                     "paused_chars": 0 if paused else None,
                     "images": {"refs": int(applied.get("refs") or 0), "inline": int(applied.get("inline") or 0)},
                     "vision": {"cache_hits": 0, "cache_misses": 0}})
            print(f"[ws-session] rid={rid[:8]} finish={'pause' if paused else 'cancel'} (during prefill) {tag}",
                  flush=True)
        else:
            out.put(_error(rid, str(e)[:300], "generation_error"))
            traceback.print_exc()
    finally:
        out.unregister(rid)
        if state is not None:
            with state.cond:
                if state.active is not None and state.active.get("rid") == rid:
                    state.active = None
                state.cond.notify_all()


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _start_resume(svc, rid: str, out, loop, image_cache) -> dict:
    """Pop a paused generation and start its continuation thread; returns RESUME_ACK payload."""
    with _PAUSED_LOCK:
        state = _PAUSED.pop(rid, None)
    if state is None:
        return {"type": "state", "state": "RESUME_ACK", "rid": rid, "found": False}
    with state.cond:
        rec = state.paused if state.paused is not None and state.paused.get("rid") == rid else None
        state.paused = None
    if rec is None:
        return {"type": "state", "state": "RESUME_ACK", "rid": rid, "found": False}
    ev = threading.Event()
    ev._strata_key = getattr(svc, "api_key", None)
    out.register(rid, ev, state)
    partial_text = str(rec.get("partial_text") or "")
    threading.Thread(
        target=_run_session_gen,
        args=(svc, rid, rec.get("msg") or {}, out, loop, image_cache),
        kwargs={"resume_state": state, "resume_record": rec, "ev": ev},
        daemon=True,
    ).start()
    return {
        "type": "state", "state": "RESUME_ACK", "rid": rid, "found": True,
        "partial_chars": len(partial_text),
        "continue": bool(partial_text),
        "session_id": state.sid,
    }


async def _handle(ws, svc):
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()
    out = _SessionOut(loop, q)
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
                    print(f"[ws-session-image] dropped binary frame: {err}", flush=True)
                continue
            try:
                msg = json.loads(raw)
            except Exception:  # noqa: BLE001
                continue
            t = msg.get("type")
            if t in ("session_open", "session_info"):
                sid = str(msg.get("session_id") or "")
                if not sid:
                    out.put(_error("", "session_id required", "bad_request"))
                    continue
                if t == "session_open":
                    state, created = REGISTRY.get_or_create(sid)
                else:
                    state = REGISTRY.get(sid)
                    if state is None:
                        out.put({"type": "state", "state": "SESSION_INFO", "session_id": sid, "exists": False,
                                 "version": 0, "messages": 0, "paused": False})
                        continue
                with state.cond:
                    info = state.info_locked()
                info["created"] = created if t == "session_open" else False
                info["state"] = "SESSION_OPEN" if t == "session_open" else "SESSION_INFO"
                out.put({"type": "state", **info})
            elif t in ("append", "sync"):
                sid = str(msg.get("session_id") or "")
                if not sid:
                    out.put(_error(str(msg.get("rid") or ""), "session_id required", "bad_request"))
                    continue
                if t == "append":
                    state = REGISTRY.get(sid)
                    if state is None:
                        out.put(_error(str(msg.get("rid") or ""), f"unknown session: {sid}", "unknown_session",
                                       session_id=sid))
                        continue
                else:
                    state, _created = REGISTRY.get_or_create(sid)
                ok, info = _apply_context_op(state, msg, image_cache, op=t)
                if not ok:
                    out.put(info)
                    continue
                out.put({"type": "state", "state": "APPEND_ACK" if t == "append" else "SYNC_ACK",
                         "session_id": sid, **info})
            elif t == "gen":
                rid = str(msg.get("rid") or uuid.uuid4().hex)
                threading.Thread(
                    target=_run_session_gen,
                    args=(svc, rid, msg, out, loop, image_cache),
                    daemon=True,
                ).start()
            elif t == "pause":
                rid = str(msg.get("rid") or "")
                found, kind = out.pause(rid)
                print(f"[ws-session] pause rid={rid[:8]} found={found} kind={kind}", flush=True)
                out.put({"type": "state", "state": "PAUSE_ACK", "rid": rid, "found": found, "kind": kind})
            elif t == "cancel":
                rid = str(msg.get("rid") or "")
                found, kind = out.cancel(rid)
                out.put({"type": "state", "state": "CANCEL_ACK", "rid": rid, "found": found, "kind": kind})
            elif t == "resume":
                rid = str(msg.get("rid") or "")
                ack = _start_resume(svc, rid, out, loop, image_cache)
                print(f"[ws-session] resume rid={rid[:8]} found={ack.get('found')} "
                      f"partial_chars={ack.get('partial_chars', 0)}", flush=True)
                out.put(ack)
            elif t == "session_close":
                sid = str(msg.get("session_id") or "")
                state = REGISTRY.get(sid)
                dropped = REGISTRY.drop(sid)
                if state is not None:
                    with state.cond:
                        if state.paused is not None:
                            _drop_paused_index(state.paused.get("rid"))
                        state.paused = None
                        if state.active is not None:
                            state.active["cancel_intent"] = True
                            state.active["ev"].set()
                out.put({"type": "state", "state": "SESSION_CLOSED", "session_id": sid, "found": dropped})
    except websockets.ConnectionClosed:
        pass
    finally:
        stop.set()
        pumper.cancel()


def start_ws_session(svc, port: int):
    """独立线程跑 asyncio WS server；与 HTTP 同进程共享 svc/engine。"""
    def run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        async def main():
            async with websockets.serve(lambda ws: _handle(ws, svc), "0.0.0.0", port,
                                        max_size=64 * 1024 * 1024):
                print(f"[strata-ws-session] stateful session WS on :{port}", flush=True)
                await asyncio.Future()
        loop.run_until_complete(main())
    threading.Thread(target=run, daemon=True, name="strata-ws-session").start()
