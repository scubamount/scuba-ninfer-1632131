"""Narrow OmO Native provider registration without credential-bearing backups.

Only a new provider entry is serialized. Unrelated registry bytes remain intact.
In-place writes are not crash-atomic; cooperating writers must honor the file lock.
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import stat
from contextlib import contextmanager
from urllib.parse import urlsplit


def make_entry(base_url: str, model_id: str, context: int,
               output_tokens: int = 8192, *, engine: str = 'ninfer', model_name: str | None = None) -> dict:
    """Build the explicit, unauthenticated loopback OmO Native entry."""
    if engine not in ('ninfer', 'llama.cpp'):
        raise ValueError('Unsupported local engine')
    if not isinstance(base_url, str) or base_url != base_url.strip():
        raise ValueError("A loopback HTTP /v1 URL is required")
    try:
        url = urlsplit(base_url)
        host = url.hostname
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
        valid = (loopback and url.scheme == "http" and url.port is not None
                 and url.port > 0 and url.path == "/v1" and "?" not in base_url
                 and "#" not in base_url and url.username is None and url.password is None
                 and not any(ord(c) < 33 for c in base_url))
    except (ValueError, TypeError):
        valid = False
    if not valid:
        raise ValueError("A loopback HTTP /v1 URL with explicit port is required")
    if (not isinstance(model_id, str) or not model_id or model_id != model_id.strip()
            or any(ord(c) < 32 for c in model_id)):
        raise ValueError("A nonempty exact model identifier is required")
    if (type(context) is not int or type(output_tokens) is not int
            or output_tokens <= 0 or context < output_tokens):
        raise ValueError("Context must contain the positive output token reserve")
    if model_name is not None and (not isinstance(model_name, str) or not model_name
            or len(model_name) > 160 or any(ord(c) < 32 for c in model_name)):
        raise ValueError('Model display name must be nonempty text without controls')
    return {
        "baseUrl": base_url, "api": "openai-completions",
        "apiKey": "local-no-auth", "authHeader": False,
        "compat": {
            "supportsStore": False, "supportsDeveloperRole": False,
            "supportsReasoningEffort": engine == 'ninfer', "supportsUsageInStreaming": True,
            # LFM always reasons, without low/medium/high effort controls.
            # NInfer cannot combine a forced call opener with requested thinking.
            # Native keeps its plan reminder and ordinary automatic tool calls.
            "supportsForcedToolChoice": False,
            "maxTokensField": "max_tokens", "thinkingFormat": "reasoning_effort",
        },
        "models": [{
            "id": model_id, "name": model_name or f"Local {'NInfer' if engine == 'ninfer' else 'llama.cpp'} ({model_id})", "reasoning": True,
            "input": ["text"], "contextWindow": context, "maxTokens": output_tokens,
            "defaultThinkingLevel": "low",
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }],
    }


class RegistrationError(RuntimeError):
    """A safe registration failure; messages never include registry contents."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise RegistrationError("Duplicate JSON object keys are not allowed")
        result[key] = value
    return result


def _constant(_value):
    raise RegistrationError("Nonstandard JSON constants are not allowed")


def _object_spans(text, start):
    """Return member value spans and the closing brace of a validated object."""
    decoder = json.JSONDecoder()
    members = {}
    pos = start + 1
    while True:
        while text[pos] in " \t\r\n":
            pos += 1
        if text[pos] == "}":
            return members, pos
        key, pos = decoder.raw_decode(text, pos)
        while text[pos] in " \t\r\n":
            pos += 1
        pos += 1  # colon; full document was already validated
        while text[pos] in " \t\r\n":
            pos += 1
        value_start = pos
        _, pos = decoder.raw_decode(text, pos)
        members[key] = (value_start, pos)
        while text[pos] in " \t\r\n":
            pos += 1
        if text[pos] == ",":
            pos += 1


def _exact(left, right):
    """JSON equality without Python's bool/int coercion or reserialization."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_exact(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_exact(a, b) for a, b in zip(left, right))
    return left == right


def _splice(before, entry, provider_name):
    bom = b"\xef\xbb\xbf" if before.startswith(b"\xef\xbb\xbf") else b""
    text = before[len(bom):].decode("utf-8")
    document = json.loads(text, object_pairs_hook=_pairs, parse_constant=_constant)
    if not isinstance(document, dict):
        raise RegistrationError("Registry root must be a JSON object")
    providers = document.get("providers", {})
    if not isinstance(providers, dict):
        raise RegistrationError("Registry providers must be a JSON object")
    encoded = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
    member = json.dumps(provider_name) + ":" + encoded
    root, root_end = _object_spans(text, len(text) - len(text.lstrip()))
    if "providers" not in root:
        start = end = root_end
        replacement = ("," if root else "") + '"providers":{' + member + "}"
    else:
        spans, close = _object_spans(text, root["providers"][0])
        if provider_name in providers:
            existing = providers[provider_name]
            if _exact(existing, entry):
                return before
            models = existing.get("models") if isinstance(existing, dict) else None
            owned = (isinstance(existing, dict)
                     and all(existing.get(key) == entry[key] for key in ("baseUrl", "api", "apiKey"))
                     and existing.get("authHeader") is False
                     and isinstance(models, list) and len(models) == 1
                     and isinstance(models[0], dict)
                     and models[0].get("id") == entry["models"][0]["id"])
            if not owned:
                raise RegistrationError("Existing provider conflicts with the requested entry")
            start, end = spans[provider_name]
            replacement = encoded
        else:
            start = end = close
            replacement = ("," if spans else "") + member
    return bom + (text[:start] + replacement + text[end:]).encode("utf-8")


def _read(fd):
    os.lseek(fd, 0, os.SEEK_SET)
    chunks = []
    while chunk := os.read(fd, 65536):
        chunks.append(chunk)
    return b"".join(chunks)


def _write(fd, data):
    os.lseek(fd, 0, os.SEEK_SET)
    remaining = memoryview(data)
    while remaining:
        written = os.write(fd, remaining)
        if written <= 0:
            raise OSError("Registry write made no progress")
        remaining = remaining[written:]
    os.ftruncate(fd, len(data))
    os.fsync(fd)


@contextmanager
def _lock(fd):
    if os.name == "nt":
        import msvcrt
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)


def _same_file(path, fd):
    try:
        target = path.lstat()
        opened = os.fstat(fd)
    except OSError:
        return False
    return (stat.S_ISREG(target.st_mode) and target.st_nlink == 1
            and (target.st_dev, target.st_ino) == (opened.st_dev, opened.st_ino))


def register(path: Path, entry: dict, provider_name: str = "local-ninfer") -> dict:
    """Splice one provider into models.json, returning only a nonsecret receipt.

    No backup or temporary registry is made. An exceptional write restores the
    in-memory preimage to the same open file. A crash/power loss cannot roll back.
    Advisory locks and a preimage check cannot exclude noncooperating writers.
    """
    fd = None
    created = False
    try:
        if not isinstance(provider_name, str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", provider_name):
            raise RegistrationError("Invalid provider name")
        model = entry["models"][0]
        for engine in ('ninfer', 'llama.cpp'):
            canonical = make_entry(entry["baseUrl"], model["id"], model["contextWindow"],
                                   model["maxTokens"], engine=engine, model_name=model.get('name'))
            if _exact(entry, canonical):
                break
        # Serialize only the proposed nonsecret entry; never the existing document.
        if not _exact(entry, canonical):
            raise RegistrationError("Only an explicit local provider entry is accepted")
        entry = canonical
        path = Path(path)
        if path.name != "models.json" or not path.parent.is_dir():
            raise RegistrationError("An existing OmO agent directory is required")
        flags = os.O_RDWR | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except FileNotFoundError:
            if path.parent.name != "agent" or path.parent.parent.name != ".omo":
                raise RegistrationError("New registries require an existing .omo/agent directory")
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
        if not _same_file(path, fd):
            raise RegistrationError("Registry must be a regular file without aliases")
        with _lock(fd):
            before = _read(fd)
            if created:
                if before:
                    raise RegistrationError("New registry changed before registration")
                encoded = json.dumps(entry, ensure_ascii=False, separators=(",", ":"))
                after = ('{"providers":{' + json.dumps(provider_name) + ':' + encoded + '}}\n').encode("utf-8")
            else:
                after = _splice(before, entry, provider_name)
            before_hash = hashlib.sha256(before).hexdigest()
            if not _same_file(path, fd) or hashlib.sha256(_read(fd)).hexdigest() != before_hash:
                raise RegistrationError("Registry changed before write; registration refused")
            if after != before:
                try:
                    _write(fd, after)
                    if not _same_file(path, fd) or _read(fd) != after:
                        raise OSError("Registry write verification failed")
                except BaseException:
                    try:
                        _write(fd, before)
                    except BaseException:
                        raise RegistrationError("Registry write and in-place rollback failed; inspect original file") from None
                    raise RegistrationError("Registry write failed; original bytes restored in place") from None
            return {
                "before_sha256": None if created else before_hash,
                "after_sha256": hashlib.sha256(after).hexdigest(),
                "provider": provider_name, "model": model["id"],
                "context": model["contextWindow"], "changed": after != before,
            }
    except RegistrationError:
        raise
    except Exception:
        raise RegistrationError("Registry registration refused or failed") from None
    finally:
        if fd is not None:
            empty_identity = None
            try:
                if created and _same_file(path, fd) and not _read(fd):
                    opened = os.fstat(fd)
                    empty_identity = (opened.st_dev, opened.st_ino)
            except OSError:
                raise RegistrationError("Registry cleanup inspection failed") from None
            finally:
                os.close(fd)
            # Windows denies unlink while the CRT file handle is open. Close
            # first, then recheck identity and emptiness; never remove a new file
            # installed at the same path by another writer.
            if empty_identity is not None:
                try:
                    current = path.lstat()
                    if ((current.st_dev, current.st_ino) == empty_identity
                            and stat.S_ISREG(current.st_mode) and current.st_nlink == 1
                            and current.st_size == 0):
                        path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    raise RegistrationError("Failed to remove empty newly created registry") from None
