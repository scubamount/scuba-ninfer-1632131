"""Opt-in, CPU-only exact-row proposal preparation. No runtime promotion.

CLI (Python 3.10+, stdlib only):
  python -B tools/prepare_proposal.py --run --source-root ENGINE_CHECKOUT
    --deployment-root ASSETS --model-config ASSETS/metadata --gguf INPUT.gguf
    --baseline BASELINE.ninfer --out NEW.ninfer --python CONVERTER_PYTHON
    --proposal-rows 65536
The example is split for readability; supply one command in your shell. Without
--run, even supplied paths are inert. --model-config is a directory, not a file.

Success prints one hash/count/geometry-only JSON receipt to stdout (capture it
explicitly); exit 2 refuses unsafe input/conversion/verification. Output parent
must exist beneath deployment-root and outside source-root/model-config. Output
and matching .receipt.json must not exist. Conversion uses an exclusive sibling
OUT.preparing directory, 2 CPU threads, offline model-library environment and a
3600-second converter timeout. Failure retains staging for explicit inspection;
there is no automatic overwrite, retry, profile edit, model load or promotion.
Successful publication retains any converter metadata sidecar in the staging
folder and reports staging_retained; it never recursively deletes that evidence.
Single-file output and same-volume hard links are required for no-clobber publish.

API:
  installed_reader(source_root): context yielding the installed Artifact class.
  verify_artifacts(baseline, candidate, proposal_rows=65536): open Artifact objects
    -> safe receipt; raises ValueError on drift; readers remain caller-owned.
  prepare_candidate(paths, proposal_rows=65536): explicit side-effecting operation;
    paths is a mapping of the CLI's underscore-named keys to pathlib.Path values.

Existing components/config, resources, Uses/auxiliaries, logical ranges and every
encoded object must match. Only proposal additions, instance name/provenance,
physical IDs/offsets/framing may differ. Physical regrouping is conservatively
refused rather than interpreting opaque codecs; full-vs-full-range views and
aliases are normalized. Recipe config normalization drift is NOT waived.
"""
from __future__ import annotations

import argparse
import errno
import os
import hashlib
import json
import struct
from math import prod
from pathlib import Path
from contextlib import contextmanager
import importlib
import sys
import subprocess
from types import ModuleType

CHUNK_BYTES = 1024 * 1024
ENGINE_REVISION = 'b06908ba3caa4f73269274fc7984b96f16d4295c'
# SHA256 of the inspected pinned source, not a claim that these six files cover
# every dependency. Missing reader dependencies fail closed when imported.
PINNED_FILES = {
    'tools/artifact/reader.py': '5fbff7696b229be638287caa8a8943b3fcba7becc02bba0553e9a967d95cc2f2',
    'tools/artifact/schema.py': 'f434ae48b86cb3615f52647ac5e217b256f7de13f97349cebc313fbe73bdf889',
    'tools/convert/__main__.py': 'dd533478091f9ecfc73da2732d4683c9a5fd01e7308ff2d79840a111b7229ef1',
    'tools/convert/proposal.py': 'bf4790567998ad65b87f07de64bc4ff6a50c6f8f76e10aebb6e519c705fe388e',
    'tools/convert/gguf_blocks.py': '3fe663b292b59f166dc45c4863b6541868f102bb7810b2c1ef0f7ab46872fcfa',
    'tools/convert/qwen3_5.py': '406c019939af77dde45e59904f32c1063435c4c9b9997914edc1d525cef2f140',
}


def hash_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(CHUNK_BYTES), b''):
            digest.update(chunk)
    return digest.hexdigest()


def source_hash(path):
    """Hash reviewed Python text with universal newlines (Windows checkout safe)."""
    with Path(path).open('r', encoding='utf-8', newline=None) as stream:
        text = stream.read(CHUNK_BYTES + 1)
    if len(text) > CHUNK_BYTES:
        raise ValueError('engine source exceeds bounded source limit')
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def verify_source(root):
    """Pin the reviewed converter/reader seams, without Git or subprocesses."""
    result = {}
    for relative, expected in PINNED_FILES.items():
        try:
            actual = source_hash(root / relative)
        except OSError as error:
            raise ValueError('required installed engine source is unavailable') from error
        if actual != expected:
            raise ValueError('installed engine source differs from pinned source: ' + relative)
        result[relative] = actual
    return result


def digest_json(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode('utf-8')).hexdigest()


def object_signature(artifact, object_id):
    """Metadata via by_id; payload only via the reader's bounded iterator."""
    obj = artifact.by_id[object_id]
    digest = hashlib.sha256()
    count = 0
    for chunk in artifact.iter_object(object_id, chunk_bytes=CHUNK_BYTES):
        digest.update(chunk)
        count += len(chunk)
    if count != obj.bytes:
        raise ValueError('truncated object payload')
    metadata = ((obj.kind, obj.format, obj.layout, tuple(obj.shape), obj.divisors)
                if obj.kind == 'tensor' else (obj.kind, obj.encoding))
    return (*metadata, obj.bytes, digest.hexdigest())


def normalized_binding(binding, artifact, signatures):
    """Retain logical ranges (views) without depending on physical object IDs.

    Deliberately fail closed on physical regrouping: a range is qualified by its
    complete encoded parent descriptor/hash, so opaque codecs are never guessed.
    """
    if set(binding) == {'object'}:
        obj = artifact.by_id[binding['object']]
        parts = [{'object': obj.id, 'range': [0, prod(obj.shape)]}]
    elif set(binding) == {'parts'} and binding['parts']:
        parts = binding['parts']
    else:
        raise ValueError('unsupported binding')
    result = []
    for part in parts:
        obj = artifact.by_id[part['object']]
        begin, end = part['range']
        if obj.kind != 'tensor' or not 0 <= begin < end <= prod(obj.shape):
            raise ValueError('unsafe binding range')
        result.append((signatures[obj.id], begin, end))
    return result


def snapshot(artifact, *, exclude_proposal=False):
    """Private comparable semantics, never raw resources or encoded weight bytes."""
    signatures = {obj.id: object_signature(artifact, obj.id) for obj in artifact.objects}
    bindings = {name: normalized_binding(value, artifact, signatures)
                for name, value in artifact.directory.bindings.items()
                if not (exclude_proposal and name.startswith('proposal/'))}
    components = {}
    for name, value in artifact.directory.components.items():
        component = dict(value)
        component['resources'] = {role: signatures[object_id]
                                  for role, object_id in value.get('resources', {}).items()}
        if exclude_proposal and name == 'text':
            component.pop('proposal', None)
        components[name] = component
    uses = []
    for value in artifact.directory.uses:
        if exclude_proposal and value['parameter'].startswith('proposal/'):
            continue
        use = dict(value)
        use['auxiliaries'] = {role: normalized_binding(binding, artifact, signatures)
                              for role, binding in value.get('auxiliaries', {}).items()}
        uses.append(use)
    uses.sort(key=lambda use: (use['parameter'], use['input']))
    metadata = {key: value for key, value in artifact.directory.metadata.items() if key != 'name'}
    excluded = set()
    if exclude_proposal:
        for name in ('proposal/head', 'proposal/token_ids'):
            binding = artifact.directory.bindings.get(name, {})
            if set(binding) == {'object'}:
                excluded.add(binding['object'])
            elif set(binding) == {'parts'}:
                excluded.update(part['object'] for part in binding['parts'])
    inventory = sorted((sig for name, sig in signatures.items() if name not in excluded), key=repr)
    return {'bindings': bindings, 'components': components, 'uses': uses, 'metadata': metadata,
            'objects': inventory}


def full_object(artifact, name):
    binding = artifact.directory.bindings[name]
    if set(binding) == {'object'}:
        return artifact.by_id[binding['object']]
    if set(binding) == {'parts'} and len(binding['parts']) == 1:
        part = binding['parts'][0]
        obj = artifact.by_id[part['object']]
        if part['range'] == [0, prod(obj.shape)]:
            return obj
    raise ValueError('exact-row preparation requires an unsplit complete head/IDs binding')


def stream_units(artifact, object_id, unit_bytes):
    """Yield small units from bounded object reads, including awkward boundaries."""
    pending = b''
    for chunk in artifact.iter_object(object_id, chunk_bytes=CHUNK_BYTES):
        data = pending + chunk
        end = len(data) - len(data) % unit_bytes
        for start in range(0, end, unit_bytes):
            yield data[start:start + unit_bytes]
        pending = data[end:]
    if pending:
        raise ValueError('truncated encoded unit')


def validate_baseline(baseline, rows):
    """Cheap metadata admission before conversion, with bounded row geometry."""
    if type(rows) is not int or not 0 < rows <= 65536:
        raise ValueError('proposal rows must be in 1..65536')
    if (set(baseline.directory.components) != {'text', 'mtp'}
            or baseline.directory.components['text'].get('proposal') is not None
            or baseline.directory.components['mtp'].get('target') != 'text'
            or any(name.startswith('proposal/') for name in baseline.directory.bindings)
            or not any(name.startswith('mtp/') for name in baseline.directory.bindings)):
        raise ValueError('baseline must contain text/mtp and no proposal')
    head = full_object(baseline, 'text/output_head')
    if (head.kind != 'tensor' or len(head.shape) != 2
            or not 0 < head.shape[0] <= 248320 or not 0 < head.shape[1] <= 5120
            or head.shape[1] % 256 or head.format != 'gguf_iq4_xs'
            or head.layout != 'gguf_blocks_v1' or head.divisors != 1
            or head.bytes != head.shape[0] * (head.shape[1] // 256) * 136):
        raise ValueError('baseline output head is not supported bounded exact-row IQ4_XS')
    config = baseline.directory.components['text']['config']
    if (config.get('vocab_size') != head.shape[0] or config.get('hidden_size') != head.shape[1]
            or rows > head.shape[0]):
        raise ValueError('baseline head/config geometry mismatch')
    return head


def verify_artifacts(baseline, candidate, *, proposal_rows=65536):
    """Verify encoded preservation and row/ID correspondence using Artifact API.

    No validate-all or read_object calls. Returned receipt contains only hashes,
    counts, formats and numeric geometry; never config/resource/payload contents.
    """
    head = validate_baseline(baseline, proposal_rows)
    if candidate.directory.components.get('text', {}).get('proposal') != {
            'domain': 'indexed', 'rows': proposal_rows}:
        raise ValueError('indexed proposal descriptor mismatch')
    additions = set(candidate.directory.bindings) - set(baseline.directory.bindings)
    if additions != {'proposal/head', 'proposal/token_ids'}:
        raise ValueError('only proposal head/token-ID bindings may be added')
    proposal_uses = [use for use in candidate.directory.uses
                     if use['parameter'].startswith('proposal/')]
    if (len(proposal_uses) != 1 or proposal_uses[0]['parameter'] != 'proposal/head'
            or proposal_uses[0]['input'] != 'mtp/final_hidden'
            or proposal_uses[0].get('auxiliaries')
            or set(proposal_uses[0]) - {'parameter', 'input', 'activation_policy', 'auxiliaries'}):
        raise ValueError('unexpected proposal Uses/auxiliaries')
    before = snapshot(baseline)
    after = snapshot(candidate, exclude_proposal=True)
    if digest_json(before) != digest_json(after):
        changed = ', '.join(key for key in before if digest_json(before[key]) != digest_json(after[key]))
        raise ValueError('baseline semantics mismatch: ' + changed)
    proposal = full_object(candidate, 'proposal/head')
    ids_object = full_object(candidate, 'proposal/token_ids')
    vocab, width = head.shape
    row_bytes = width // 256 * 136
    if (tuple(proposal.shape) != (proposal_rows, width) or proposal.format != head.format
            or proposal.layout != head.layout or proposal.divisors != head.divisors
            or proposal.bytes != proposal_rows * row_bytes):
        raise ValueError('proposal shape/encoding/bytes mismatch')
    if (tuple(ids_object.shape) != (proposal_rows,) or ids_object.format != 'int32'
            or ids_object.divisors != 1 or ids_object.bytes != proposal_rows * 4):
        raise ValueError('proposal token-ID shape/encoding/bytes mismatch')
    ids = [struct.unpack('<i', unit)[0] for unit in stream_units(candidate, ids_object.id, 4)]
    if len(ids) != proposal_rows or len(set(ids)) != proposal_rows or any(
            not 0 <= value < vocab for value in ids):
        raise ValueError('proposal token IDs must be unique and in vocabulary domain')
    wanted = set(ids)
    hashes = {row: hashlib.sha256(data).digest()
              for row, data in enumerate(stream_units(baseline, head.id, row_bytes))
              if row in wanted}
    seen = 0
    for row, data in enumerate(stream_units(candidate, proposal.id, row_bytes)):
        if row >= len(ids) or hashlib.sha256(data).digest() != hashes[ids[row]]:
            raise ValueError('proposal is not an exact row of the original output head')
        seen += 1
    if seen != proposal_rows:
        raise ValueError('proposal exact row count mismatch')
    return {'schema_version': 1, 'status': 'verified-exact-rows',
            'baseline_semantics_sha256': digest_json(before),
            'candidate_preserved_semantics_sha256': digest_json(after),
            'proposal_head_sha256': object_signature(candidate, proposal.id)[-1],
            'proposal_ids_sha256': object_signature(candidate, ids_object.id)[-1],
            'preserved_bindings': len(before['bindings']), 'preserved_uses': len(before['uses']),
            'preserved_objects': len(before['objects']),
            'proposal_rows': proposal_rows, 'vocabulary_size': vocab, 'hidden_size': width,
            'format': head.format, 'layout': head.layout,
            'token_id_min': min(ids), 'token_id_max': max(ids),
            'additional_encoded_bytes': proposal.bytes + ids_object.bytes}


def conversion_command(paths, template, rows):
    """Return existing converter argv and an explicitly CPU/bounded-thread env."""
    if type(rows) is not int or not 0 < rows <= 65536:
        raise ValueError('proposal rows must be in 1..65536')
    command = [str(paths['python']), '-B', '-m', 'tools.convert',
        '--model', str(paths['model_config']), '--source', 'gguf=' + str(paths['gguf']),
        '--recipe', 'qwen3_8_27b_gguf', '--components', 'text,mtp',
        '--device', 'cpu', '--proposal', '--proposal-rows', str(rows),
        '--resource', 'chat_template.jinja=' + str(template),
        '--rows-per-chunk', '512', '--out', str(paths['out'])]
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', NUMEXPR_NUM_THREADS='2')
    return command, env


def validate_paths(paths):
    """Resolve explicit local inputs; refuse overwrite and source/config writes."""
    if any(value is None for value in paths.values()):
        raise ValueError('all local path arguments are required with --run')
    if paths['out'].is_symlink():
        raise ValueError('output symlink is unsafe')
    paths = {name: Path(value).expanduser().resolve() for name, value in paths.items()}
    for name in ('source_root', 'deployment_root', 'model_config'):
        if not paths[name].is_dir():
            raise ValueError(name + ' must be an existing directory')
    for name in ('gguf', 'baseline', 'python'):
        if not paths[name].is_file():
            raise ValueError(name + ' must be an existing local file')
    out = paths['out']
    receipt = Path(str(out) + '.receipt.json')
    if out.exists() or receipt.exists() or receipt.is_symlink():
        raise ValueError('output or receipt already exists')
    if (not out.is_relative_to(paths['deployment_root']) or out == paths['deployment_root']
            or out.is_relative_to(paths['source_root'])
            or out.is_relative_to(paths['model_config'])
            or out in (paths['baseline'], paths['gguf'], paths['python'])
            or out.suffix != '.ninfer' or paths['gguf'].suffix != '.gguf'
            or not out.parent.is_dir()):
        raise ValueError('unsafe output/input scope or suffix; output parent must already exist')
    return paths


def matched_metadata(root, baseline):
    """Check raw geometry and exact original template, not guessed recipe config.

    Full normalized component/config/Use equivalence is checked AFTER conversion;
    a recipe normalization difference is a refusal, not silently waived drift.
    """
    with (root / 'config.json').open('r', encoding='utf-8') as stream:
        text = stream.read(CHUNK_BYTES + 1)
    if len(text) > CHUNK_BYTES:
        raise ValueError('model configuration exceeds bounded metadata limit')
    raw = json.loads(text)
    config = raw.get('text_config', raw)
    expected = baseline.directory.components['text']['config']
    for key in ('hidden_size', 'vocab_size', 'num_hidden_layers', 'max_position_embeddings'):
        if key in expected and config.get(key) != expected[key]:
            raise ValueError('model configuration geometry mismatch: ' + key)
    template = root / 'chat_template.jinja'
    if not template.is_file() or template.is_symlink():
        raise ValueError('original chat template must be a regular local metadata file')
    resource = baseline.directory.components['text'].get('resources', {}).get('chat_template.jinja')
    if resource is None or hash_file(template) != object_signature(baseline, resource)[-1]:
        raise ValueError('original chat template does not byte-match baseline resource')
    return template


@contextmanager
def installed_reader(root):
    """Load only the engine's stdlib artifact package, not converter/torch init."""
    name = '_proposal_engine_artifact_' + hashlib.sha256(str(root).encode()).hexdigest()[:16]
    if name in sys.modules:
        raise ValueError('installed reader namespace is already in use')
    package = ModuleType(name)
    package.__path__ = [str(root / 'tools/artifact')]
    sys.modules[name] = package
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        try:
            reader = importlib.import_module(name + '.reader').Artifact
        except (ImportError, AttributeError) as error:
            raise ValueError('installed stdlib Artifact reader/dependencies unavailable') from error
        yield reader
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + '.'):
                del sys.modules[key]
        sys.dont_write_bytecode = previous


def prepare_candidate(paths, *, proposal_rows=65536):
    """Explicit-run operation; return a stdout-ready hash/count-only receipt.

    Convert into an exclusively-created sibling .preparing directory. Publish a
    verified single-file artifact using a same-volume, no-overwrite hard link.
    Failed staging is intentionally retained, never promoted or auto-deleted.
    This does not load a model, register a profile, or benchmark anything.
    """
    paths = validate_paths(paths)
    # Validate rows before any writes or subprocesses.
    conversion_command(paths, paths['model_config'] / 'chat_template.jinja', proposal_rows)
    pins = verify_source(paths['source_root'])
    with installed_reader(paths['source_root']) as Artifact:
        with Artifact(paths['baseline']) as baseline:
            validate_baseline(baseline, proposal_rows)
            template = matched_metadata(paths['model_config'], baseline)
            initial = digest_json(snapshot(baseline))
            out = paths['out']
            staging = out.parent / (out.name + '.preparing')
            staging.mkdir(mode=0o700, exist_ok=False)
            staged = staging / out.name
            command, env = conversion_command({**paths, 'out': staged}, template, proposal_rows)
            env.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', HF_DATASETS_OFFLINE='1')
            try:
                subprocess.run(command, cwd=str(paths['source_root']), env=env,
                               check=True, timeout=3600, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except subprocess.SubprocessError as error:
                raise ValueError('CPU converter failed or exceeded 3600-second limit; staging retained') from error
            if verify_source(paths['source_root']) != pins:
                raise ValueError('engine source changed during conversion')
            with Artifact(staged) as candidate:
                if len(candidate.directory.files) != 1:
                    raise ValueError('multi-file candidate is not supported for atomic publication')
                receipt = verify_artifacts(baseline, candidate, proposal_rows=proposal_rows)
                if receipt['baseline_semantics_sha256'] != initial:
                    raise ValueError('baseline changed during conversion')
                receipt.update(engine_reviewed_revision=ENGINE_REVISION,
                               reviewed_source_sha256=digest_json(pins),
                               baseline_file_bytes=baseline.file_bytes,
                               baseline_file_sha256=hash_file(paths['baseline']),
                               candidate_file_bytes=candidate.file_bytes,
                               candidate_file_sha256=hash_file(staged),
                               file_size_delta=candidate.file_bytes - baseline.file_bytes)
            validate_paths(paths)
            # Unlike rename/replace, link refuses an already-existing destination
            # on both NTFS and POSIX. No unsafe overwrite fallback is allowed.
            os.link(staged, out)
            with Artifact(out) as published:
                if (published.file_bytes != receipt['candidate_file_bytes']
                        or hash_file(out) != receipt['candidate_file_sha256']):
                    raise ValueError('published candidate read-back mismatch; no receipt issued')
            staged.unlink()
            receipt['staging_retained'] = False
            try:
                staging.rmdir()
            except OSError as error:
                if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    raise
                # Preserve the converter's metadata sidecar. Publication and
                # readback already succeeded; auxiliary files are not a failure
                # and must never trigger a blind recursive cleanup or retry.
                receipt['staging_retained'] = True
            return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    for name in ('source-root', 'deployment-root', 'model-config', 'gguf', 'baseline', 'out', 'python'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--proposal-rows', type=int, default=65536)
    args = parser.parse_args(argv)
    if not args.run:
        print('Inert: pass --run with explicit local paths to prepare a candidate.')
        return 0
    paths = {name: getattr(args, name) for name in
             ('source_root', 'deployment_root', 'model_config', 'gguf', 'baseline', 'out', 'python')}
    try:
        receipt = prepare_candidate(paths, proposal_rows=args.proposal_rows)
    except (ValueError, OSError) as error:
        print('Preparation refused: ' + (str(error) if type(error) is ValueError else type(error).__name__),
              file=sys.stderr)
        return 2
    print(json.dumps(receipt, sort_keys=True, allow_nan=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
