"""SoCLaaS chat completions for the QuAC development and evaluation runner."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time


BASE_URL = "https://soclaas-api.comp.nus.edu.sg/v1"
DEFAULT_SECRET_FILE = Path(__file__).resolve().parent.parent / "secrets" / ".secrets"
MODEL_ID = re.compile(r"[a-zA-Z0-9_./:-]{1,120}")
USAGE_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
CURL_TRAILER = b"\nQUAC_CURL_METADATA\t"


@dataclass(frozen=True)
class Provider:
    base_url: str
    model: str
    api_key: str = field(repr=False)


def load_provider(secrets_path=None):
    path = Path(secrets_path) if secrets_path is not None else DEFAULT_SECRET_FILE
    names = ("OPENAI_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY")
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.fullmatch(r"(?:export\s+)?([A-Z_]+)\s*=\s*(.*)", line)
            if not match:
                raise ValueError("Invalid settings file (line contents suppressed)")
            key, value = match.groups()
            value = value.strip()
            if value.startswith(('"', "'")):
                if len(value) < 2 or value[-1] != value[0]:
                    raise ValueError("Invalid quoted setting")
                value = value[1:-1]
            if key in names:
                values[key] = value
    # Explicit file wins. Environment is a fallback for portable installations.
    for name in names:
        if not values.get(name):
            values[name] = os.environ.get(name, "")
    if values["OPENAI_BASE_URL"].rstrip("/") != BASE_URL:
        raise ValueError("Set OPENAI_BASE_URL to the SoCLaaS HTTPS v1 endpoint")
    if not MODEL_ID.fullmatch(values["OPENAI_MODEL"]):
        raise ValueError("Set OPENAI_MODEL to a valid SoCLaaS model identifier")
    key = values["OPENAI_API_KEY"]
    if not re.fullmatch(r"[!-~]+", key):
        raise ValueError("Set OPENAI_API_KEY to a token without whitespace")
    return Provider(BASE_URL, values["OPENAI_MODEL"], key)


def request_body(provider, messages, max_tokens):
    return {
        "model": provider.model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "response_format": {"type": "json_object"},
        "store": False,
        "reasoning_effort": "none",
    }


def clean_usage(value):
    if not isinstance(value, dict):
        return None
    counts = {k: value[k] for k in USAGE_FIELDS if type(value.get(k)) is int and value[k] >= 0}
    for group in ("prompt_tokens_details", "completion_tokens_details"):
        raw = value.get(group)
        if isinstance(raw, dict):
            counts[group] = {
                k: v for k, v in raw.items()
                if k in ("cached_tokens", "reasoning_tokens", "audio_tokens",
                         "accepted_prediction_tokens", "rejected_prediction_tokens")
                and type(v) is int and v >= 0
            }
    return counts or None


def read_stream(body, result):
    pieces = []
    done = False
    try:
        for event in body.decode("utf-8").replace("\r\n", "\n").split("\n\n"):
            data = "\n".join(line[5:].lstrip() for line in event.splitlines() if line.startswith("data:"))
            if not data:
                continue
            if done:
                return "INVALID_STREAM"
            if data.strip() == "[DONE]":
                done = True
                continue
            part = json.loads(data)
            if not isinstance(part, dict) or part.get("error"):
                return "STREAM_ERROR"
            model = part.get("model")
            if isinstance(model, str) and MODEL_ID.fullmatch(model):
                if result["model"] and result["model"] != model:
                    return "MODEL_CHANGED_IN_STREAM"
                result["model"] = model
            result["usage"] = clean_usage(part.get("usage")) or result["usage"]
            for choice in part.get("choices", []):
                if choice.get("index", 0) != 0:
                    continue
                delta = choice.get("delta") or {}
                if delta.get("tool_calls") or delta.get("function_call"):
                    return "UNEXPECTED_TOOL_CALL"
                if delta.get("reasoning_content"):
                    result["reasoning_observed"] = True
                if isinstance(delta.get("content"), str):
                    pieces.append(delta["content"])
                if choice.get("finish_reason"):
                    reason = choice["finish_reason"]
                    result["finish_reason"] = reason if reason in ("stop", "length", "content_filter") else "other"
    except (ValueError, TypeError, AttributeError):
        return "INVALID_STREAM"
    finally:
        result["content"] = "".join(pieces)
    if not done or result["finish_reason"] != "stop":
        return "OUTPUT_TRUNCATED" if result["finish_reason"] == "length" else "INCOMPLETE_STREAM"
    details = (result["usage"] or {}).get("completion_tokens_details", {})
    if result["reasoning_observed"] or details.get("reasoning_tokens", 0) > 0:
        return "UNEXPECTED_REASONING"
    return None


def retry_delay(header):
    if not header:
        return 5.0
    if header.isdigit():
        return min(31, int(header[:10]))
    try:
        delta = parsedate_to_datetime(header) - datetime.now(timezone.utc)
        return max(0.0, delta.total_seconds())
    except (TypeError, ValueError, OverflowError):
        return 5.0


def attempt(provider, path, timeout):
    result = {"error": None, "content": "", "model": None, "usage": None,
              "http_status": None, "finish_reason": None, "reasoning_observed": False}
    # -q disables curlrc. No redirects. The key travels only in the header pipe.
    args = ["curl", "-q", "--silent", "--proto", "=https", "--max-redirs", "0",
            "--max-time", str(timeout), "--connect-timeout", str(min(timeout, 20)),
            "--max-filesize", "4000000", "--header", "@-", "--header", "Content-Type: application/json",
            "--data-binary", "@" + str(path), "--write-out",
            CURL_TRAILER.decode() + "%{http_code}\t%{content_type}\t%header{retry-after}",
            BASE_URL + "/chat/completions"]
    header = ("Authorization: Bearer " + provider.api_key + "\n").encode("ascii")
    try:
        proc = subprocess.run(args, input=header, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              timeout=timeout + 3)
    except subprocess.TimeoutExpired:
        result["error"] = "TIMEOUT"
        return result, None
    except OSError:
        result["error"] = "CURL_UNAVAILABLE"
        return result, None
    body, sep, trailer = proc.stdout.rpartition(CURL_TRAILER)
    fields = trailer.decode("utf-8", errors="replace").split("\t", 2) if sep else []
    delay = None
    if len(fields) == 3 and re.fullmatch(r"[1-5]\d\d", fields[0]):
        result["http_status"] = int(fields[0])
        delay = retry_delay(fields[2]) if result["http_status"] == 429 else None
    if result["http_status"] == 200 and fields[1].split(";")[0].lower().strip() == "text/event-stream":
        result["error"] = read_stream(body, result)
    elif result["http_status"] == 200:
        result["error"] = "EXPECTED_SSE"
    else:
        result["error"] = f"HTTP_{result['http_status']}" if result["http_status"] else "INVALID_HTTP"
    if proc.returncode:
        codes = {5: "DNS_FAILURE", 6: "DNS_FAILURE", 7: "CONNECT_FAILURE",
                 28: "TIMEOUT", 35: "TLS_FAILURE", 60: "TLS_FAILURE", 63: "RESPONSE_TOO_LARGE"}
        result["error"] = codes.get(proc.returncode, "TRANSPORT_ERROR")
    # Suppress a credential if a malformed or malicious response echoes it.
    if provider.api_key in result["content"] or provider.api_key in (result["model"] or ""):
        result.update(content="", model=None, error="CREDENTIAL_ECHO")
    return result, delay


def call_chat(provider, messages, *, max_tokens=2048, timeout_seconds=120, max_attempts=2):
    if provider.base_url != BASE_URL or not MODEL_ID.fullmatch(provider.model):
        raise ValueError("Unsupported provider configuration")
    if not (1 <= max_tokens <= 65536 and 1 <= timeout_seconds <= 600 and 1 <= max_attempts <= 3):
        raise ValueError("Invalid transport limits")
    payload = json.dumps(request_body(provider, messages, max_tokens), ensure_ascii=False,
                         separators=(",", ":")).encode("utf-8")
    started = time.monotonic()
    attempts = []
    # A private temporary payload file lets curl consume auth headers from stdin,
    # keeping credentials and source text out of process arguments.
    with tempfile.NamedTemporaryFile(suffix=".json") as request:
        request.write(payload)
        request.flush()
        for number in range(1, max_attempts + 1):
            call_started = time.monotonic()
            last, delay = attempt(provider, request.name, timeout_seconds)
            elapsed = round(time.monotonic() - call_started, 3)
            info = {k: v for k, v in last.items() if k != "content"}
            attempts.append(dict(info, number=number, elapsed_seconds=elapsed))
            if last["error"] != "HTTP_429" or number == max_attempts or delay is None or delay > 30:
                break
            attempts[-1]["backoff_seconds"] = delay
            time.sleep(delay)
    return dict(last, status="error" if last["error"] else "ok", attempts=attempts,
                request_sha256=hashlib.sha256(payload).hexdigest(),
                elapsed_seconds=round(time.monotonic() - started, 3))
