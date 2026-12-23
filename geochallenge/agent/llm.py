"""Pluggable LLM backends for the geolocation agent.

One small interface: ``complete(messages, tools=None) -> {"text", ...}``.

- ``opencode`` (default): the local OpenCode CLI, run non-interactively.
- ``claude``: headless Claude Code (``claude -p``) on the owner's own Claude plan, isolated
  from this project's instructions and memory (default model: sonnet).
- ``session``: an interactive agent session (e.g. a Claude Code subagent) is the brain:
  each turn's prompt goes to OUT/session/turn_NNN.prompt.txt and the loop waits for
  turn_NNN.reply.txt; images are listed by path for the session to open.
- ``chat``: any OpenAI-compatible chat-completions endpoint.
- ``anthropic``: the Anthropic Messages API.
- ``command:<cmd>``: pipe the prompt to an arbitrary command.

A seeing brain gets image files with every call (``complete(..., attachments=[...])``):
``opencode`` passes them as ``--file``, ``claude`` as base64 image blocks, ``session``
lists them by path and ``chat`` sends data-URL image parts; the other
backends cannot attach images and refuse them (run the agent with ``--text-only``).

API keys are read from the environment at call time; they are never written
to disk or echoed into logs.

Quotas: a free-usage or plan limit raises ``LLMQuotaError`` (with ``retry_after_s`` when
the provider says when it lifts) instead of retrying for nothing; OpenCode waits out a
limit that lifts within QUOTA_WAIT_MAX_S. ``deadline`` (set by the agent loop to the end
of the run's time budget) caps every call and every wait.
"""
import contextlib
import json
import os
import random
import re
import shlex
import subprocess
import sys
import tempfile
import time

from ..util import cache_dir, thread_env


# the multimodal OpenCode model a seeing brain uses when no --model is given
OPENCODE_VISION_MODEL = "opencode/muse-ember-1.1-free"
# the Claude model a `--llm claude` brain uses when no --model is given
CLAUDE_MODEL = "sonnet"
VISION_BACKENDS = ("opencode", "claude", "session", "chat")
# replies of `claude -p` that mean "try again later" rather than a broken request
CLAUDE_RETRY_MARKERS = ("overloaded", "rate limit", "rate_limit", "529", "503", "timeout")
# replies of `claude -p` that mean the Claude plan's usage limit is reached (lower case; the
# CLI's own wording, e.g. "You've hit your limit · resets 3pm", "Claude AI usage limit
# reached|1765400000"). Narrow on purpose: "(not your usage limit)" is a server hiccup.
CLAUDE_QUOTA_MARKERS = (
    "hit your limit", "hit your usage limit", "hit your session limit", "hit your fast limit",
    "hit your monthly spend limit", "hit your channel's monthly spend limit",
    "usage limit reached", "spend limit reached",
    "out of extra usage", "out of usage credits", "org is out of usage",
    "credit balance is too low", "credit balance too low", "usage is paused for your organization",
)
CLAUDE_WEEKLY_MODEL_LIMIT = re.compile(r"\breached your [\w.-]+ limit for this week\b")
QUOTA_WAIT_MAX_S = 900                 # a limit that lifts within this is waited out
QUOTA_RETRY_MIN_S = 1.0                # avoid immediate retries when the provider reports zero
QUOTA_JITTER = 0.2                     # ... plus 0-20 %, so parallel runs do not collide
QUOTA_BACKOFF_S = (30, 60, 120, 240)   # a limit without a retry time: back off, then give up
QUOTA_WAITS_MAX = len(QUOTA_BACKOFF_S)  # waits per call, whatever their kind


class LLMError(RuntimeError):
    pass


class LLMQuotaError(LLMError):
    """The brain's quota is used up: retrying within this run cannot help.

    ``retry_after_s``: seconds until the provider says the limit lifts (None when it did
    not say); ``wait_s``: seconds this call already spent waiting."""

    def __init__(self, message, retry_after_s=None, wait_s=0.0):
        super().__init__(message)
        self.retry_after_s = None if retry_after_s is None else round(float(retry_after_s), 1)
        self.wait_s = round(float(wait_s or 0.0), 1)


def _now():
    return time.time()


class BaseLLM:
    name = "base"
    model = None
    timeout = 600
    deadline = None  # epoch seconds: the end of the run's time budget (set by run_agent)

    def complete(self, messages, tools=None, attachments=None):
        raise NotImplementedError

    def _time_left(self):
        return None if self.deadline is None else self.deadline - _now()

    def _call_timeout(self):
        """Seconds one backend call may take: the timeout, cut to what the budget has left."""
        left = self._time_left()
        if left is None:
            return self.timeout
        if left < 1:
            raise LLMError("the run's time budget is used up: no brain call")
        return min(self.timeout, left)


def _no_images(backend, attachments):
    if attachments:
        raise LLMError(f"the {backend} backend cannot attach images: run the agent with "
                       "--text-only, or use --llm opencode, claude, session or chat")


_RETRY_AFTER_MS = re.compile(r'"retryAfterMs"\s*:\s*(\d+(?:\.\d+)?)')
OPENCODE_LIMIT_MARKERS = ("FreeUsageLimit", "Free usage limit", '"status":429',
                          '"status": 429', "free-limit")


def _seconds_from_ms(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number / 1000.0 if number >= 0 else None


def opencode_limit(errors, stdout, stderr):
    """(limited, retry_after_s) of one OpenCode call that returned no text.

    ``errors`` are the ``{"type": "error"}`` events of its JSON output, e.g.
    ``{"error": {"type": "provider.free-limit", "status": 429, "retryAfterMs": 61749000}}``.
    Without a structured limit event the whole of stderr and the non-JSON stdout lines are
    searched (never the JSON events: a tool result there may quote "429"); the retry time
    is None when nothing says when the limit lifts."""
    for error in errors:
        body = error.get("error") if isinstance(error.get("error"), dict) else error
        kind = str(body.get("type") or "")
        message = str(body.get("message") or "")
        if body.get("status") == 429 or "free-limit" in kind or "FreeUsageLimit" in kind \
                or "usage limit" in message.lower() or "rate limit" in message.lower():
            return True, _seconds_from_ms(body.get("retryAfterMs", error.get("retryAfterMs")))
    plain = [line for line in (stdout or "").splitlines() if not line.strip().startswith("{")]
    text = (stderr or "") + "\n" + "\n".join(plain)
    if any(mark in text for mark in OPENCODE_LIMIT_MARKERS) or "rate limit" in text.lower():
        match = _RETRY_AFTER_MS.search(text)
        return True, (_seconds_from_ms(match.group(1)) if match else None)
    return False, None


class OpenCodeLLM(BaseLLM):
    """The local OpenCode CLI as the brain: text in and out, images attached.

    ``model`` may be one id or a comma-separated rotation: a model that answers with a
    free-usage limit is blocked until its ``retryAfterMs`` (or, without one, until the
    next back-off) and the next model is tried. When every model is blocked the call
    waits for the soonest one if that is at most QUOTA_WAIT_MAX_S away (plus 0-20 %
    jitter), backs off 30/60/120/240 s when no model said when, and otherwise raises
    LLMQuotaError at once; every call starts its own waits. ``opencode run`` is invoked
    non-interactively with JSON output; only text parts are kept. The prompt is one
    self-contained message (no session), so every step is reproducible and nothing leaks
    between runs. ``attachments`` (image paths) go in as ``--file PATH`` before the
    prompt, on every model of the rotation.
    """
    name = "opencode"
    DEFAULT = None  # the key of OpenCode's own default model (no --model)

    def __init__(self, model=None, timeout=600, binary=None, cwd=None):
        models = [part.strip() for part in (model or "").split(",") if part.strip()]
        self.models = models
        self.model = models[0] if models else None
        self.blocked = {}  # model (or DEFAULT) -> epoch it may be tried again, None: unknown
        self.waits = 0
        self.timeout = timeout
        self.binary = binary or os.environ.get("OPENCODE_BIN", "opencode")
        self.cwd = cwd or os.getcwd()

    @property
    def exhausted(self):
        """The models blocked by a usage limit right now."""
        now = _now()
        return {key for key, until in self.blocked.items() if until is None or until > now}

    def _available(self, key):
        until = self.blocked.get(key, 0.0)
        return until is not None and until <= _now()

    def _next_model(self, attempted):
        """(True, model) for the model to try next (None: OpenCode's default), else
        (False, None) when no model remains available in this retry round."""
        keys = self.models or [self.DEFAULT]
        for key in ([self.model] if self.model in keys else []) + keys:
            if key not in attempted and self._available(key):
                self.blocked.pop(key, None)
                self.model = key
                return True, key
        return False, None

    def _wait_or_raise(self, waited, errors):
        """Sleep until a blocked model may be tried again; LLMQuotaError when that is too
        far away, past the run's deadline, or this call already waited QUOTA_WAITS_MAX
        times. Returns the seconds slept."""
        now = _now()
        known = [until - now for until in self.blocked.values() if until is not None]
        soonest = max(0.0, min(known)) if known else None
        ladder = (QUOTA_BACKOFF_S[self.waits] if None in self.blocked.values()
                  and self.waits < len(QUOTA_BACKOFF_S) else None)
        last = errors[-1] if errors else "no model left"
        if self.waits >= QUOTA_WAITS_MAX or (soonest is None and ladder is None):
            raise LLMQuotaError(f"every OpenCode model is rate-limited after {self.waits} "
                                f"waits: {last}", retry_after_s=soonest, wait_s=waited)
        if soonest is not None and soonest > QUOTA_WAIT_MAX_S and ladder is None:
            raise LLMQuotaError(f"OpenCode usage limit: lifts in {soonest:.0f} s, more than "
                                f"{QUOTA_WAIT_MAX_S} s: {last}", retry_after_s=soonest,
                                wait_s=waited)
        options = [value for value in (soonest if soonest is not None
                                       and soonest <= QUOTA_WAIT_MAX_S else None, ladder)
                   if value is not None]
        delay = min(options)
        if soonest is not None and delay == soonest:
            delay = max(delay, QUOTA_RETRY_MIN_S) * (1.0 + random.uniform(0.0, QUOTA_JITTER))
        left = self._time_left()
        if left is not None and delay >= left:
            raise LLMQuotaError(f"OpenCode usage limit: waiting {delay:.0f} s would pass the "
                                f"run's time budget ({max(left, 0):.0f} s left): {last}",
                                retry_after_s=soonest if soonest is not None else delay,
                                wait_s=waited)
        time.sleep(delay)
        self.waits += 1
        for key, until in list(self.blocked.items()):
            if until is None or until <= now + delay:  # back-off served, or limit lifted
                del self.blocked[key]
        return delay

    def _prompt(self, messages, seeing=False):
        parts = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content") or ""
            if isinstance(content, list):
                content = "\n".join(part.get("text", "") for part in content
                                   if isinstance(part, dict))
            parts.append(f"[{role.upper()}]\n{content}")
        if seeing:
            head = ("You are a completion endpoint inside a geolocation agent. The attached "
                    "images are part of this message: look at them. Do not run tools, do not "
                    "read other files, do not ask questions: reply with the requested text "
                    "(usually one JSON object) and nothing else.\n\n")
        else:
            head = ("You are a plain text completion endpoint inside a geolocation agent. "
                    "Do not run tools, do not read files, do not ask questions: reply with "
                    "the requested text (usually one JSON object) and nothing else.\n\n")
        return head + "\n\n".join(parts)

    def complete(self, messages, tools=None, attachments=None):
        files = [os.path.abspath(path) for path in attachments or []]
        prompt = self._prompt(messages, seeing=bool(files))
        errors, waited = [], 0.0
        attempted = set()
        self.waits = 0  # every call gets its own waits: an earlier call's never carry over
        while True:
            ready, model = self._next_model(attempted)
            if not ready:
                waited += self._wait_or_raise(waited, errors)
                attempted.clear()
                continue
            command = [self.binary, "run", "--format", "json"]
            if model:
                command += ["--model", model]
            for path in files:  # one string per --file: the prompt stays the positional
                command += ["--file", path]
            command.append(prompt)
            started = _now()
            timeout = self._call_timeout()
            try:
                proc = subprocess.run(command, cwd=self.cwd, capture_output=True,
                                      text=True, timeout=timeout,
                                      env=thread_env())
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"opencode did not answer within {timeout:.0f}s") from exc
            except OSError as exc:
                raise LLMError(f"could not run opencode ({self.binary}): {exc}") from exc
            texts, tools, error_events = [], [], []
            for line in (proc.stdout or "").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    texts.append(line)
                    continue
                if not isinstance(event, dict):
                    continue
                part = event.get("part") or {}
                if event.get("type") == "error":
                    error_events.append(event)
                elif event.get("type") == "text" and part.get("text"):
                    texts.append(part["text"])
                elif part.get("type") == "tool":  # the brain runs no tools: make any visible
                    if str(part.get("tool")) not in tools:
                        tools.append(str(part.get("tool")))
            text = "\n".join(texts).strip()
            if tools:
                print(f"[opencode] WARNING: {model or 'opencode'} ran tools {sorted(set(tools))} "
                      "although the brain must not run tools", file=sys.stderr, flush=True)
            if text:
                return {"text": text, "backend": self.name, "tools_used": tools,
                        "model": model or "opencode-default",
                        "exhausted_models": sorted(key or "opencode-default"
                                                   for key in self.exhausted),
                        "seconds": round(_now() - started, 1), "wait_s": round(waited, 1)}
            limited, retry_after = opencode_limit(error_events, proc.stdout, proc.stderr)
            if limited:
                attempted.add(model)
                self.blocked[model] = None if retry_after is None else _now() + retry_after
                errors.append(f"{model or 'opencode-default'}: free usage limit"
                              + (f" (retry after {retry_after:.0f} s)"
                                 if retry_after is not None else ""))
                continue
            messages_ = [str(((event.get("error") or {}) if isinstance(event.get("error"), dict)
                              else event).get("message") or "") for event in error_events]
            detail = ((proc.stderr or "").strip() or "; ".join(filter(None, messages_))
                      or (proc.stdout or "").strip())[-400:]
            ran = f"; tools run: {tools}" if tools else ""
            raise LLMError(f"opencode returned no text (exit {proc.returncode}{ran}): {detail}")


class ClaudeCodeLLM(BaseLLM):
    """Headless Claude Code (``claude -p``) as the brain, on the owner's own Claude plan.

    The brain must see the prompt and the attached images and nothing else: this project's
    Claude memory and instructions name past answers. So every call runs with no built-in
    tools (``--tools ""``), no MCP servers (``--strict-mcp-config``), no settings, hooks or
    plugins (``--setting-sources ""``), no saved session, auto-memory off
    (``CLAUDE_CODE_DISABLE_AUTO_MEMORY=1``) and in ``brain_dir``: an empty folder under the
    cache that is its own git repository, so the project's memory (keyed by repository)
    is not found. The system messages become ``--system-prompt``; the rest is one
    stream-json user message, images first as base64 blocks. ``cost_usd`` is reported.
    """
    name = "claude"

    def __init__(self, model=None, timeout=600, binary=None, brain_dir=None,
                 max_retries=2, backoff=30):
        self.model = model or CLAUDE_MODEL
        self.timeout = timeout
        self.binary = binary or os.environ.get("CLAUDE_BIN", "claude")
        self.brain_dir = brain_dir
        self.max_retries = max_retries
        self.backoff = backoff
        self.cost_usd = 0.0

    def _workdir(self):
        """The isolated working folder (created once): refuses to run without it."""
        path = self.brain_dir or cache_dir("claude_brain")
        os.makedirs(path, exist_ok=True)
        repository = os.path.join(path, ".git")
        head = os.path.join(repository, "HEAD")
        if not os.path.isfile(head):
            try:  # made aside and renamed: calls that begin together would meet in one `git init`
                with tempfile.TemporaryDirectory(dir=path) as aside:
                    subprocess.run(["git", "init", "-q", aside], check=True, capture_output=True,
                                   timeout=30)
                    with contextlib.suppress(OSError):  # another call was faster
                        os.rename(os.path.join(aside, ".git"), repository)
                if not os.path.isfile(head):
                    raise OSError(f"{repository} is no whole repository: remove it")
            except (OSError, subprocess.SubprocessError) as exc:
                raise LLMError(f"cannot isolate the claude brain in {path} (git init "
                               f"failed: {exc}); refusing to run it in the project") from exc
        self.brain_dir = path
        return path

    @staticmethod
    def _message(messages, attachments):
        import base64
        import mimetypes
        system, user = [], []
        for message in messages:
            content = message.get("content") or ""
            if isinstance(content, list):
                content = "\n".join(part.get("text", "") for part in content
                                    if isinstance(part, dict))
            (system if message.get("role") == "system" else user).append(content)
        blocks = []
        for path in attachments or []:
            mime = mimetypes.guess_type(path)[0] or "image/jpeg"
            with open(path, "rb") as handle:
                data = base64.b64encode(handle.read()).decode()
            blocks.append({"type": "image",
                           "source": {"type": "base64", "media_type": mime, "data": data}})
        blocks.append({"type": "text", "text": "\n\n".join(user) or "(no message)"})
        head = ("You are a completion endpoint inside a geolocation agent. "
                + ("The attached images are part of this message: look at them. "
                   if attachments else "")
                + "Reply with the requested text (usually one JSON object) and nothing else.")
        line = json.dumps({"type": "user",
                           "message": {"role": "user", "content": blocks}})
        return "\n\n".join(system) or head, line + "\n"

    def complete(self, messages, tools=None, attachments=None):
        try:
            system, stdin = self._message(messages, attachments)
        except OSError as exc:
            raise LLMError(f"cannot attach an image: {exc}") from exc
        command = [self.binary, "-p", "--model", self.model, "--tools", "",
                   "--strict-mcp-config", "--setting-sources", "",
                   "--no-session-persistence", "--input-format", "stream-json",
                   "--output-format", "stream-json", "--verbose",
                   "--system-prompt", system]
        env = thread_env()
        env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] = "1"
        cwd = self._workdir()
        attempt, waited = 0, 0.0
        while True:
            started = _now()
            timeout = self._call_timeout()
            try:
                proc = subprocess.run(command, input=stdin, cwd=cwd, capture_output=True,
                                      text=True, timeout=timeout, env=env)
            except subprocess.TimeoutExpired as exc:
                raise LLMError(f"claude did not answer within {timeout:.0f}s") from exc
            except OSError as exc:
                raise LLMError(f"could not run claude ({self.binary}): {exc}") from exc
            result, used, model, resets, plain = None, [], self.model, None, []
            for raw in (proc.stdout or "").splitlines():
                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    plain.append(raw)
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == "system" and event.get("model"):
                    model = event["model"]
                if event.get("type") == "assistant":
                    for block in (event.get("message") or {}).get("content") or []:
                        if block.get("type") == "tool_use" and block.get("name") not in used:
                            used.append(str(block.get("name")))
                if event.get("type") == "rate_limit_event":
                    info = event.get("rate_limit_info") or {}
                    if isinstance(info, dict) and info.get("status") == "rejected":
                        resets = info.get("resetsAt", resets)
                if event.get("type") == "result":
                    result = event
            if used:
                print(f"[claude] WARNING: {model} ran tools {sorted(used)} although the "
                      "brain has none", file=sys.stderr, flush=True)
            text = str((result or {}).get("result") or "").strip()
            if result and not result.get("is_error") and text and "{" not in text:
                # a limit notice may come back as an ordinary reply; an action is always a
                # JSON object, so only a reply without one can be the notice
                quota = claude_quota(text, resets)
                if quota is not None:
                    raise LLMQuotaError(f"Claude plan usage limit reached: {text[-400:]}",
                                        retry_after_s=None if quota == "unknown" else quota,
                                        wait_s=waited)
            if result and not result.get("is_error") and text:
                cost = float(result.get("total_cost_usd") or 0.0)
                self.cost_usd += cost
                return {"text": text, "backend": self.name, "model": model,
                        "tools_used": used, "cost_usd": round(cost, 6),
                        "seconds": round(_now() - started, 1), "wait_s": round(waited, 1)}
            # the failure's own words: the result text, else stderr and non-JSON output (the
            # JSON frames of a normal call carry rate_limit_event, which is no failure)
            detail = (text or "\n".join([(proc.stderr or "").strip()] + plain)).strip()[-400:]
            quota = claude_quota(detail, resets)
            if quota is not None:
                retry_after = quota if quota != "unknown" else None
                raise LLMQuotaError(f"Claude plan usage limit reached: {detail}",
                                    retry_after_s=retry_after, wait_s=waited)
            if (attempt < self.max_retries
                    and any(mark in detail.lower() for mark in CLAUDE_RETRY_MARKERS)):
                delay = min(self.backoff * (2 ** attempt), 600)
                left = self._time_left()
                if left is not None and delay >= left:
                    raise LLMError(f"claude failed and the run's time budget has no room for "
                                   f"a retry: {detail}")
                time.sleep(delay)
                waited += delay
                attempt += 1
                continue
            raise LLMError(f"claude returned no answer (exit {proc.returncode}): {detail}")


_LEGACY_RESET = re.compile(r"usage limit reached\|(\d{9,11})")


def claude_quota(detail, resets_at=None):
    """Seconds until a Claude plan limit resets, "unknown" when the reply says the limit is
    reached but not when it resets, None when the reply is no plan limit.

    Only the failure text decides (CLAUDE_QUOTA_MARKERS); a rejected rate_limit_event alone
    never does, its ``resetsAt`` (epoch seconds) only dates a limit the text names."""
    lowered = (detail or "").lower()
    if not (any(mark in lowered for mark in CLAUDE_QUOTA_MARKERS)
            or CLAUDE_WEEKLY_MODEL_LIMIT.search(lowered)):
        return None
    legacy = _LEGACY_RESET.search(lowered)
    for epoch in ((legacy.group(1) if legacy else None), resets_at):
        try:
            seconds = float(epoch) - _now()
        except (TypeError, ValueError):
            continue
        return max(0.0, seconds)
    return "unknown"


class SessionLLM(BaseLLM):
    """An interactive agent session as the brain (``--llm session``), by file handshake.

    Each brain turn writes ``OUT/session/turn_NNN.prompt.txt`` and waits for the session
    to write ``turn_NNN.reply.txt`` (written whole: the session writes a temporary file
    and renames it, or the loop waits until the text parses as it is read). The session
    keeps its own context, so after turn 1 the static head (rules, command catalog,
    action format) and the unchanged prelude block are left out of the prompt file;
    turn 1 carries everything. Attached images are listed by absolute path for the
    session to open; the query photo is listed on turn 1 and whenever new images join.
    The loop stays in charge: it runs every command, keeps the evidence ledger and
    judges the final answer exactly as with any other brain.

    A session that may not write files (a read-only agent) answers in its own messages
    instead: ``TURN 001 REPLY: {...}`` in a text block (or a tool call's input) of its
    transcript. The transcript paths are listed one per line in
    ``OUT/session/transcripts.txt`` (read on every poll, so they can be added after the
    loop starts); only assistant text and tool-call inputs count, never thinking blocks,
    and the last reply for a turn wins.
    """
    name = "session"
    PRELUDE_HEAD = "PRELUDE RESULTS (first look at the photo):"

    def __init__(self, out=None, model=None, timeout=1200, poll=2.0):
        self.dir = os.path.join(out or ".", "session")
        self.model = model or "session"
        self.timeout = timeout
        self.poll = poll
        self.turn = 0
        self._offsets = {}   # transcript path -> bytes already parsed
        self._partial = {}   # transcript path -> an unfinished last line
        self._said = {}      # turn number -> reply text found in a transcript
        self.full_turn = None  # the turn whose prompt file holds the rules and catalog

    def _transcripts(self):
        listing = os.path.join(self.dir, "transcripts.txt")
        if not os.path.exists(listing):
            return []
        with open(listing, encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]

    def _scan(self):
        """Read new transcript lines; remember each turn's latest marked reply."""
        marker = re.compile(r"TURN\s+(\d{1,4})\s+REPLY:\s*")
        for path in self._transcripts():
            try:
                with open(path, "rb") as handle:
                    handle.seek(self._offsets.get(path, 0))
                    chunk = handle.read()
                    self._offsets[path] = handle.tell()
            except OSError:
                continue
            lines = (self._partial.pop(path, b"") + chunk).split(b"\n")
            self._partial[path] = lines.pop()  # no newline yet: finish it next time
            for raw in lines:
                try:
                    event = json.loads(raw.decode("utf-8", "replace"))
                except json.JSONDecodeError:
                    continue
                if event.get("type") != "assistant":
                    continue
                for block in (event.get("message") or {}).get("content") or []:
                    if block.get("type") == "text":
                        texts = [block.get("text") or ""]
                    elif block.get("type") == "tool_use":
                        texts = [value for value in (block.get("input") or {}).values()
                                 if isinstance(value, str)]
                    else:
                        continue  # thinking drafts never count
                    for text in texts:
                        for found in marker.finditer(text):
                            rest = text[found.end():]
                            start, end = rest.find("{"), rest.rfind("}")
                            for stop in range(end, start, -1):  # the longest whole object
                                if rest[stop] == "}" and _looks_whole(rest[start:stop + 1]):
                                    self._said[int(found.group(1))] = rest[start:stop + 1]
                                    break

    def _body(self, messages):
        """The prompt text of this turn. The first decision prompt (the first one with a
        STEP line) is written whole and every later turn points at its file; a turn before
        it, such as the visual inventory, is written whole too and is not pointed at."""
        user = "\n\n".join((message.get("content") or "") for message in messages
                            if message.get("role") != "system"
                            and isinstance(message.get("content"), str))
        cut = user.find("\nSTEP ")
        if self.full_turn is None:
            if cut >= 0 or self.turn == 1 and not self._inventory(messages):
                self.full_turn = self.turn
            return "\n\n".join(message["content"] for message in messages
                               if isinstance(message.get("content"), str) and message["content"])
        ref = f"turn_{self.full_turn:03d}.prompt.txt"
        body = user[cut + 1:] if cut >= 0 else user
        start = body.find(self.PRELUDE_HEAD)
        if start >= 0:  # unchanged since turn 1: drop it up to the next section heading
            rest = body[start + len(self.PRELUDE_HEAD):]
            heads = [rest.find("\n" + head) for head in
                     ("CURRENT HYPOTHESES:", "EVIDENCE LEDGER", "COMMANDS ALREADY RUN:",
                      "REGION CONSENSUS", "FULL RESULT OF THE LAST COMMAND", "WARNING: ")]
            heads = [index for index in heads if index >= 0]
            tail = rest[min(heads) + 1:] if heads else ""
            body = (body[:start] + "(prelude results, visual inventory and the tools run "
                    f"from it unchanged: see {ref})\n" + tail)
        return f"(rules, command catalog and reply format unchanged: see {ref})\n" + body

    @staticmethod
    def _inventory(messages):
        """True for the visual-inventory call (inventory.py): it carries no rules."""
        from .inventory import INVENTORY_SYSTEM
        return any(message.get("content") == INVENTORY_SYSTEM for message in messages)

    def complete(self, messages, tools=None, attachments=None):
        timeout = self._call_timeout()
        deadline = time.monotonic() + timeout
        os.makedirs(self.dir, exist_ok=True)
        self.turn += 1
        name = f"turn_{self.turn:03d}"
        images = [os.path.abspath(path) for path in attachments or []]
        if self.turn > 1 and images:
            images = images[1:]  # the query photo was listed on turn 1
        lines = [self._body(messages)]
        if images:
            lines += ["", "OPEN THESE IMAGES (Read tool) BEFORE YOU DECIDE:",
                      *[f"- {path}" for path in images]]
        lines += ["", f"REPLY WITH ONE JSON OBJECT: write it to "
                      f"{os.path.abspath(os.path.join(self.dir, name + '.reply.txt'))}"
                      f" or, if you cannot write files, say it in a message as "
                      f"TURN {self.turn:03d} REPLY: {{...}}"]
        prompt_path = os.path.join(self.dir, name + ".prompt.txt")
        reply_path = os.path.join(self.dir, name + ".reply.txt")
        temporary = prompt_path + ".tmp"
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        os.replace(temporary, prompt_path)  # the session never sees half a prompt
        started = _now()
        while time.monotonic() < deadline:
            if os.path.exists(reply_path):
                with open(reply_path, encoding="utf-8") as handle:
                    text = handle.read().strip()
                if text and _looks_whole(text):
                    return {"text": text, "backend": self.name, "model": self.model,
                            "seconds": round(_now() - started, 1)}
            self._scan()
            if self.turn in self._said:
                text = self._said[self.turn]
                with open(reply_path, "w", encoding="utf-8") as handle:
                    handle.write(text + "\n")  # the record of what the session said
                return {"text": text, "backend": self.name, "model": self.model,
                        "via": "transcript", "seconds": round(_now() - started, 1)}
            time.sleep(min(self.poll, max(0.0, deadline - time.monotonic())))
        raise LLMError(f"the session wrote no reply to {reply_path} within {timeout:g}s")


def _looks_whole(text):
    """A reply file is read once it holds a complete JSON object (not half-written)."""
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return False
    try:
        json.loads(text[start:end + 1])
        return True
    except json.JSONDecodeError:
        return False


class ChatLLM(BaseLLM):
    """OpenAI-compatible chat completions (``--llm chat``).

    ``attachments`` become data-URL ``image_url`` parts of the last user message
    (the endpoint's model must accept images).
    """
    name = "chat"

    def __init__(self, model, base_url=None, key_env="OPENAI_API_KEY", timeout=300):
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")
        self.key_env = key_env
        self.timeout = timeout

    def _payload(self, messages, attachments=None):
        out = [{"role": message.get("role", "user"), "content": message.get("content")}
               for message in messages]
        if attachments:
            import base64
            import mimetypes
            users = [index for index, message in enumerate(out) if message["role"] == "user"]
            if not users:
                out.append({"role": "user", "content": ""})
                users = [len(out) - 1]
            text = out[users[-1]]["content"]
            parts = text if isinstance(text, list) else [{"type": "text", "text": text or ""}]
            for path in attachments:
                mime = mimetypes.guess_type(path)[0] or "image/jpeg"
                with open(path, "rb") as handle:
                    data = base64.b64encode(handle.read()).decode()
                parts = parts + [{"type": "image_url",
                                  "image_url": {"url": f"data:{mime};base64,{data}"}}]
            out[users[-1]] = {"role": "user", "content": parts}
        return {"model": self.model, "messages": out, "temperature": 0.0}

    def complete(self, messages, tools=None, attachments=None):
        import urllib.request
        key = os.environ.get(self.key_env)
        if not key and ("127.0.0.1" in self.base_url or "localhost" in self.base_url):
            key = "EMPTY"  # a local vLLM server needs no real key
        if not key:
            raise LLMError(f"{self.key_env} is not set: cannot use the chat backend")
        try:
            body = json.dumps(self._payload(messages, attachments)).encode()
        except OSError as exc:
            raise LLMError(f"cannot attach an image: {exc}") from exc
        request = urllib.request.Request(
            self.base_url + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        started = _now()
        try:
            with urllib.request.urlopen(request, timeout=self._call_timeout()) as response:
                data = json.loads(response.read().decode())
        except Exception as exc:  # network errors vary
            raise LLMError(f"chat completion failed: {exc}") from exc
        choices = data.get("choices") or [{}]
        text = ((choices[0].get("message") or {}).get("content") or "").strip()
        if not text:
            raise LLMError(f"chat model returned no text: {str(data)[:300]}")
        return {"text": text, "backend": self.name, "model": self.model,
                "usage": data.get("usage") or {},
                "seconds": round(_now() - started, 1)}


class AnthropicLLM(BaseLLM):
    """Anthropic Messages API (``--llm anthropic``)."""
    name = "anthropic"

    def __init__(self, model=None, base_url=None, key_env="ANTHROPIC_API_KEY",
                 timeout=300):
        self.model = model or "claude-sonnet-4-20250514"
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")
        self.key_env = key_env
        self.timeout = timeout

    def _payload(self, messages):
        system = "\n".join(message["content"] for message in messages
                           if message.get("role") == "system")
        out = [{"role": message.get("role", "user"), "content": message.get("content")}
               for message in messages if message.get("role") != "system"]
        payload = {"model": self.model, "max_tokens": 2048, "messages": out}
        if system:
            payload["system"] = system
        return payload

    def complete(self, messages, tools=None, attachments=None):
        import urllib.request
        _no_images("anthropic", attachments)
        key = os.environ.get(self.key_env)
        if not key:
            raise LLMError(f"{self.key_env} is not set: cannot use the anthropic backend")
        body = json.dumps(self._payload(messages)).encode()
        request = urllib.request.Request(
            self.base_url + "/v1/messages", data=body,
            headers={"Content-Type": "application/json", "x-api-key": key,
                     "anthropic-version": "2023-06-01"})
        started = _now()
        try:
            with urllib.request.urlopen(request, timeout=self._call_timeout()) as response:
                data = json.loads(response.read().decode())
        except LLMError:
            raise
        except Exception as exc:
            raise LLMError(f"anthropic call failed: {exc}") from exc
        text = "".join(block.get("text", "") for block in data.get("content") or []
                       if block.get("type") == "text").strip()
        if not text:
            raise LLMError(f"anthropic returned no text: {str(data)[:300]}")
        return {"text": text, "backend": self.name, "model": self.model,
                "seconds": round(_now() - started, 1)}


class CommandLLM(BaseLLM):
    """Pipe the prompt to any command (``--llm command:<cmd>``)."""
    name = "command"

    def __init__(self, command, timeout=300):
        self.argv = shlex.split(command)
        self.model = command
        self.timeout = timeout

    def complete(self, messages, tools=None, attachments=None):
        _no_images("command", attachments)
        prompt = "\n\n".join((message.get("content") or "")
                             for message in messages if isinstance(message.get("content"), str))
        started = _now()
        try:
            proc = subprocess.run(self.argv, input=prompt, capture_output=True,
                                  text=True, timeout=self._call_timeout())
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise LLMError(f"command backend failed: {exc}") from exc
        text = (proc.stdout or "").strip()
        if not text:
            raise LLMError(f"command backend returned no text: {(proc.stderr or '')[-300:]}")
        return {"text": text, "backend": self.name, "model": self.model,
                "seconds": round(_now() - started, 1)}


def make_llm(kind, model=None, base_url=None, key_env=None, timeout=600, vision=False,
             out=None):
    """Build a backend from CLI options.

    ``kind`` is opencode|claude|session|chat|anthropic|command:<cmd>. With ``vision`` (a
    brain that sees the photo) only opencode, claude, session and chat qualify; opencode
    without ``model`` uses OPENCODE_VISION_MODEL and claude CLAUDE_MODEL. An OpenCode
    rotation is taken as given (capability is not detected), so it should list
    vision-capable models only.
    """
    kind = kind or "opencode"
    if vision and kind.split(":", 1)[0] not in VISION_BACKENDS:
        raise LLMError(f"--llm {kind} cannot attach the photo: run the agent with "
                       "--text-only, or use --llm opencode, claude, session or chat")
    if kind == "opencode":
        return OpenCodeLLM(model=model or (OPENCODE_VISION_MODEL if vision else None),
                           timeout=timeout)
    if kind == "claude":
        return ClaudeCodeLLM(model=model, timeout=timeout)
    if kind == "session":
        return SessionLLM(out=out, model=model, timeout=max(timeout, 1200))
    if kind == "chat":
        if not model:
            raise LLMError("--llm chat needs --model")
        return ChatLLM(model, base_url=base_url, key_env=key_env or "OPENAI_API_KEY",
                       timeout=timeout)
    if kind == "anthropic":
        return AnthropicLLM(model, base_url=base_url,
                            key_env=key_env or "ANTHROPIC_API_KEY", timeout=timeout)
    if kind.startswith("command:"):
        return CommandLLM(kind.split(":", 1)[1], timeout=timeout)
    raise LLMError(f"unknown LLM backend '{kind}'")
