"""Bounded context-only overrides; never rewrite source profiles or client defaults.

The fixed state file is tied to exact configured source profiles. Atomic replace,
exclusive cooperating-writer lock and preimage checks reject stale saves. Like
other local files, this is not a security boundary against a malicious same-user
process swapping parent directories concurrently.
"""
import copy
import hashlib
import json
import os
from pathlib import Path
import stat
import uuid

from .backends import engine_kind

LIMIT = 65536
MAX_MODELS = 128


class ContextConflict(RuntimeError):
    """The configured source or saved settings changed since they were read."""


def fingerprint(profile):
    return hashlib.sha256(json.dumps(profile, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def bounds(profile):
    return (8192, 131072) if engine_kind(profile) == 'llama.cpp' else (16384, 262144)


def with_context(profile, value):
    low, high = bounds(profile)
    if type(value) is not int or not low <= value <= high:
        raise ValueError('Context must be an integer within the supported profile range')
    result = copy.deepcopy(profile)
    flags = result['parameters']
    if engine_kind(profile) == 'llama.cpp':
        flags['--ctx-size'] = str(value)
    else:
        flags['--max-context'] = str(value)
        flags['--kv-capacity'] = str(value)
    from .config import validate_profile
    validate_profile(result)
    return result


def _safe(path):
    # Reject links/reparse points at every existing component, not just the leaf.
    for node in (path, *path.parents):
        try:
            info = node.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ContextConflict('Context settings require paths without links')
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ContextConflict('Context settings require a regular unaliased file')


def _read(path):
    _safe(path)
    try:
        with path.open('rb') as stream:
            data = stream.read(LIMIT + 1)
    except FileNotFoundError:
        return b''
    if not data:
        raise ContextConflict('Existing context source/settings file is empty')
    if len(data) > LIMIT:
        raise ContextConflict('Context settings exceed the bounded file limit')
    return data


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ContextConflict('Duplicate context settings key')
        result[key] = value
    return result


def _decode(raw):
    if not raw:
        return {'version':1, 'models':{}}
    try:
        data = json.loads(raw, object_pairs_hook=_pairs)
        if (not isinstance(data, dict) or set(data) != {'version', 'models'}
                or type(data['version']) is not int or data['version'] != 1
                or not isinstance(data['models'], dict) or len(data['models']) > MAX_MODELS):
            raise ValueError()
        for identifier, record in data['models'].items():
            if (not isinstance(identifier, str) or len(identifier) > 512
                    or not isinstance(record, dict)
                    or set(record) != {'source_sha256', 'context_size'}
                    or not isinstance(record['source_sha256'], str)
                    or len(record['source_sha256']) != 64
                    or any(c not in '0123456789abcdef' for c in record['source_sha256'])
                    or type(record['context_size']) is not int
                    or not 8192 <= record['context_size'] <= 262144):
                raise ValueError()
        return data
    except (ValueError, TypeError, KeyError):
        raise ContextConflict('Invalid context settings document') from None


def read_settings(state_dir):
    raw = _read(Path(state_dir) / 'context-overrides.json')
    return _decode(raw), hashlib.sha256(raw).hexdigest()


def apply_settings(models, sources, state_dir):
    settings, digest = read_settings(state_dir)
    modified = set()
    for identifier, entry in models.items():
        record = settings['models'].get(identifier)
        if record is not None:
            if record['source_sha256'] != sources[identifier]['sha256']:
                raise ContextConflict('Context source changed; inspect saved overrides')
            entry['profile'] = with_context(entry['profile'], record['context_size'])
            modified.add(identifier)
    return modified, digest


def save_settings(state_dir, sources, identifier, value, expected_digest):
    source = sources[identifier]
    source_path = Path(source['path'])
    def check_source():
        raw = _read(source_path)
        try:
            actual = fingerprint(json.loads(raw.decode('utf-8-sig'), object_pairs_hook=_pairs))
        except (ValueError, UnicodeError):
            raise ContextConflict('Context source is no longer valid') from None
        if actual != source['sha256']:
            raise ContextConflict('Context source changed before save')
    check_source()
    directory = Path(state_dir)
    path = directory / 'context-overrides.json'
    _safe(path)
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / 'context-overrides.lock'
    temporary = directory / ('context-overrides-' + uuid.uuid4().hex + '.tmp')
    fd = None
    try:
        try:
            fd = os.open(lock, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except FileExistsError:
            raise ContextConflict('Another context save is reserved; inspect stale lock after a crash') from None
        before = _read(path)
        if hashlib.sha256(before).hexdigest() != expected_digest:
            raise ContextConflict('Context settings changed before save')
        settings = _decode(before)
        settings['models'][identifier] = {'source_sha256':source['sha256'], 'context_size':value}
        if len(settings['models']) > MAX_MODELS:
            raise ContextConflict('Too many saved model contexts')
        after = (json.dumps(settings, sort_keys=True, indent=2) + '\n').encode()
        if len(after) > LIMIT:
            raise ContextConflict('Context settings exceed the bounded file limit')
        with temporary.open('xb') as stream:
            stream.write(after)
            stream.flush()
            os.fsync(stream.fileno())
        check_source()
        if _read(path) != before:
            raise ContextConflict('Context settings changed before commit')
        _safe(path)
        os.replace(temporary, path)
        return hashlib.sha256(after).hexdigest()
    finally:
        if temporary.exists():
            temporary.unlink()
        if fd is not None:
            os.close(fd)
            lock.unlink()
