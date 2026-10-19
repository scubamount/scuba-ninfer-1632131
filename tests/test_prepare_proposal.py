"""Offline tests: every artifact and byte below is explicitly synthetic."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

MODULE = Path(__file__).resolve().parents[1] / 'tools' / 'prepare_proposal.py'


def load_tool():
    spec = importlib.util.spec_from_file_location('proposal_tool_under_test', MODULE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PreparationTests(unittest.TestCase):
    def test_inert_without_run_and_imports_no_numerical_libraries(self):
        self.assertTrue(MODULE.exists(), 'preparation CLI is missing')
        original = __import__
        def guarded(name, *args, **kwargs):
            self.assertNotIn(name.split('.')[0], ('torch', 'numpy'))
            return original(name, *args, **kwargs)
        with mock.patch('builtins.__import__', side_effect=guarded):
            tool = load_tool()
            with mock.patch('subprocess.run', side_effect=AssertionError('launched')):
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    self.assertEqual(tool.main([]), 0)
                self.assertIn('--run', output.getvalue())


class CommandTests(unittest.TestCase):
    def test_exact_engine_flags_and_bounded_cpu_environment(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'conversion_command'), 'command builder missing')
        paths = {k: Path('/synthetic') / k for k in
                 ('source_root', 'deployment_root', 'model_config', 'gguf', 'baseline', 'out', 'python')}
        command, env = tool.conversion_command(paths, Path('/synthetic/original.jinja'), 65536)
        self.assertEqual(command, [str(paths['python']), '-B', '-m', 'tools.convert',
            '--model', str(paths['model_config']), '--source', 'gguf=' + str(paths['gguf']),
            '--recipe', 'qwen3_8_27b_gguf', '--components', 'text,mtp',
            '--device', 'cpu', '--proposal', '--proposal-rows', '65536',
            '--resource', 'chat_template.jinja=' + str(Path('/synthetic/original.jinja')),
            '--rows-per-chunk', '512', '--out', str(paths['out'])])
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '')
        for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
            self.assertEqual(env[key], '2')
        self.assertEqual(env['PYTHONDONTWRITEBYTECODE'], '1')
        for rows in (True, 0, -1, 65537):
            with self.subTest(rows=rows), self.assertRaisesRegex(ValueError, 'rows'):
                tool.conversion_command(paths, Path('/synthetic/original.jinja'), rows)


class SyntheticArtifact:
    """Tiny fake of the inspected Artifact API; never a model measurement."""
    file_bytes: int
    def __init__(self, proposal=False, prefix='base', view=False):
        self.by_id = {}
        self.payloads = {}
        self.chunks_requested = []
        self.directory = SimpleNamespace(
            components={'text': {'config': {'vocab_size': 4, 'hidden_size': 256},
                                 'resources': {'chat_template.jinja': prefix + '/resource'}},
                        'mtp': {'config': {'architectures': ['synthetic']}, 'target': 'text'}},
            bindings={}, uses=[], metadata={'name': prefix, 'semantic': 3},
            provenance={'synthetic': prefix})
        self.add(prefix + '/head', b''.join(bytes([i]) * 136 for i in range(4)),
                 (4, 256), 'gguf_iq4_xs', 'gguf_blocks_v1')
        self.add(prefix + '/mtp', bytes(range(16)), (4,), 'fp32', 'plain_v1')
        self.add(prefix + '/resource', b'synthetic-template', kind='resource')
        self.directory.bindings = {'text/output_head': {'object': prefix + '/head'},
            'mtp/test': {'object': prefix + '/mtp'},
            'mtp/view': {'parts': [{'object': prefix + '/mtp', 'range': [1, 3]}]}}
        if view:
            self.directory.bindings['mtp/test'] = {'parts': [{'object': prefix + '/mtp', 'range': [0, 4]}]}
        self.directory.uses = [{'parameter': 'text/output_head', 'input': 'mtp/final_hidden',
                               'activation_policy': 'AllowA8',
                               'auxiliaries': {'synthetic': {'object': prefix + '/mtp'}}}]
        if proposal:
            self.directory.components['text']['proposal'] = {'domain': 'indexed', 'rows': 2}
            self.add(prefix + '/proposal', bytes([3]) * 136 + bytes([1]) * 136,
                     (2, 256), 'gguf_iq4_xs', 'gguf_blocks_v1')
            self.add(prefix + '/ids', struct.pack('<2i', 3, 1), (2,), 'int32', 'plain_v1')
            self.directory.bindings.update({'proposal/head': {'object': prefix + '/proposal'},
                                           'proposal/token_ids': {'object': prefix + '/ids'}})
            self.directory.uses.append({'parameter': 'proposal/head', 'input': 'mtp/final_hidden',
                                        'activation_policy': 'A16Only'})

    def add(self, name, data, shape=(), format='', layout='', kind='tensor'):
        self.payloads[name] = data
        self.by_id[name] = SimpleNamespace(id=name, kind=kind, shape=shape, format=format,
            layout=layout, divisors=1, bytes=len(data), offset=0, encoding='raw_bytes_v1')

    @property
    def objects(self):
        return tuple(self.by_id.values())

    def iter_object(self, object_id, *, chunk_bytes):
        assert 0 < chunk_bytes <= 1024 * 1024, 'unbounded read'
        self.chunks_requested.append(chunk_bytes)
        data = self.payloads[object_id]
        # Awkward chunk boundaries exercise streamed parsing rather than whole reads.
        for index in range(0, len(data), min(chunk_bytes, 137)):
            yield data[index:index + min(chunk_bytes, 137)]

    def read_object(self, _):
        raise AssertionError('whole-object reads forbidden')


class SnapshotTests(unittest.TestCase):
    def test_semantic_snapshot_ignores_ids_offsets_and_instance_names_but_keeps_views(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'snapshot'), 'semantic snapshot missing')
        baseline = SyntheticArtifact()
        candidate = SyntheticArtifact(prefix='renumbered', view=True)
        before, after = tool.snapshot(baseline), tool.snapshot(candidate)
        self.assertEqual(before, after)
        self.assertTrue(baseline.chunks_requested)
        candidate.directory.bindings['mtp/view']['parts'][0]['range'] = [0, 2]
        self.assertNotEqual(before, tool.snapshot(candidate))


class VerificationTests(unittest.TestCase):
    def test_exact_rows_and_safe_hash_only_receipt(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'verify_artifacts'), 'exact-row verifier missing')
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(proposal=True, prefix='candidate', view=True)
        receipt = tool.verify_artifacts(baseline, candidate, proposal_rows=2)
        self.assertEqual(receipt['status'], 'verified-exact-rows')
        self.assertEqual(receipt['proposal_rows'], 2)
        self.assertEqual(receipt['additional_encoded_bytes'], 280)
        self.assertEqual(receipt['format'], 'gguf_iq4_xs')
        self.assertEqual(receipt['preserved_bindings'], 3)
        self.assertEqual(receipt['preserved_uses'], 1)
        self.assertEqual(receipt['preserved_objects'], 3)
        self.assertEqual(receipt['token_id_min'], 1)
        self.assertEqual(receipt['token_id_max'], 3)
        text = json.dumps(receipt)
        self.assertNotIn('synthetic-template', text)
        self.assertNotIn('token_ids\"', text)
        self.assertEqual(len(receipt['baseline_semantics_sha256']), 64)
        candidate.payloads['candidate/proposal'] = bytes([2]) * 136 + bytes([1]) * 136
        with self.assertRaisesRegex(ValueError, 'exact row'):
            tool.verify_artifacts(baseline, candidate, proposal_rows=2)


    def test_rejects_unapproved_proposal_additions_and_descriptor_drift(self):
        tool = load_tool()
        def descriptor(candidate):
            candidate.directory.components['text']['proposal']['rows'] = 3
        def extra_binding(candidate):
            candidate.directory.bindings['proposal/unapproved'] = {'object': 'candidate/ids'}
        def extra_use(candidate):
            candidate.directory.uses.append({'parameter': 'proposal/token_ids', 'input': 'text/final_hidden'})
        def missing_use(candidate):
            candidate.directory.uses.pop()
        def foreign_auxiliary(candidate):
            candidate.directory.uses[-1]['auxiliaries'] = {'hidden': {'object': 'candidate/mtp'}}
        def preexisting(baseline):
            baseline.directory.components['text']['proposal'] = {'domain': 'full'}
        for change in (descriptor, extra_binding, extra_use, missing_use, foreign_auxiliary):
            with self.subTest(change=change.__name__):
                baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
                change(candidate)
                with self.assertRaises(ValueError):
                    tool.verify_artifacts(baseline, candidate, proposal_rows=2)
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
        preexisting(baseline)
        with self.assertRaises(ValueError):
            tool.verify_artifacts(baseline, candidate, proposal_rows=2)


    def test_rejects_head_config_disagreement_before_accepting_ids(self):
        tool = load_tool()
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
        for artifact in (baseline, candidate):
            artifact.directory.components['text']['config']['vocab_size'] = 3
        with self.assertRaisesRegex(ValueError, 'geometry'):
            tool.verify_artifacts(baseline, candidate, proposal_rows=2)
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
        for artifact in (baseline, candidate):
            artifact.directory.components['text']['config']['hidden_size'] = 512
        with self.assertRaisesRegex(ValueError, 'geometry'):
            tool.verify_artifacts(baseline, candidate, proposal_rows=2)


    def test_rejects_payload_use_config_resource_view_and_id_corruption(self):
        tool = load_tool()
        def target(c): c.payloads['candidate/head'] = b'Z' * 544
        def mtp(c): c.payloads['candidate/mtp'] = b'Z' * 16
        def resource(c): c.payloads['candidate/resource'] = b'Z' * len(b'synthetic-template')
        def config(c): c.directory.components['mtp']['config']['architectures'] = ['changed']
        def use(c): c.directory.uses[0]['activation_policy'] = 'A16Only'
        def auxiliary(c): c.directory.uses[0]['auxiliaries']['synthetic'] = {'parts': [{'object': 'candidate/mtp', 'range': [1, 3]}]}
        def view(c): c.directory.bindings['mtp/view']['parts'][0]['range'] = [0, 2]
        def metadata(c): c.directory.metadata['semantic'] = 4
        def extra_object(c): c.add('candidate/extra', b'Z' * 4, (1,), 'fp32', 'plain_v1')
        def duplicate_ids(c): c.payloads['candidate/ids'] = struct.pack('<2i', 1, 1)
        def negative_ids(c): c.payloads['candidate/ids'] = struct.pack('<2i', -1, 1)
        def outside_ids(c): c.payloads['candidate/ids'] = struct.pack('<2i', 4, 1)
        def truncated(c): c.payloads['candidate/ids'] = b'X' * 7
        def wrong_shape(c): c.by_id['candidate/proposal'].shape = (1, 512)
        def id_divisors(c): c.by_id['candidate/ids'].divisors = 2
        for mutation in (target, mtp, resource, config, use, auxiliary, view, metadata,
                         extra_object, duplicate_ids, negative_ids, outside_ids, truncated,
                         wrong_shape, id_divisors):
            with self.subTest(mutation=mutation.__name__):
                baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
                mutation(candidate)
                with self.assertRaises(ValueError):
                    tool.verify_artifacts(baseline, candidate, proposal_rows=2)


    def test_component_config_type_drift_is_not_hidden_by_python_numeric_equality(self):
        tool = load_tool()
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
        baseline.directory.components['text']['config']['synthetic_flag'] = True
        candidate.directory.components['text']['config']['synthetic_flag'] = 1
        with self.assertRaisesRegex(ValueError, 'components'):
            tool.verify_artifacts(baseline, candidate, proposal_rows=2)


class PreflightTests(unittest.TestCase):
    def test_existing_output_and_unsafe_scope_refused_before_converter(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'validate_paths'), 'path admission missing')
        paths = dict(source_root=Path('/synthetic/engine'), deployment_root=Path('/synthetic/deployment'),
            model_config=Path('/synthetic/deployment/configs'), gguf=Path('/synthetic/deployment/base.gguf'),
            baseline=Path('/synthetic/deployment/base.ninfer'), out=Path('/synthetic/deployment/new.ninfer'),
            python=Path('/synthetic/python'))
        # Windows rooted paths acquire a drive on resolution; the fixture must
        # compare the native absolute paths the production admission examines.
        paths = {name: value.resolve() for name, value in paths.items()}
        inputs = {paths[k] for k in ('gguf', 'baseline', 'python')}
        dirs = {paths[k] for k in ('source_root', 'deployment_root', 'model_config')}
        dirs.add(paths['out'].parent)
        with mock.patch.object(Path, 'is_file', lambda path: path in inputs), \
             mock.patch.object(Path, 'is_dir', lambda path: path in dirs), \
             mock.patch.object(Path, 'is_symlink', return_value=False), \
             mock.patch.object(Path, 'exists', return_value=False):
            self.assertEqual(tool.validate_paths(paths), paths)
            with mock.patch.object(Path, 'exists', return_value=True), self.assertRaisesRegex(ValueError, 'exists'):
                tool.validate_paths(paths)
            for out in (paths['baseline'], Path('/elsewhere/new.ninfer'),
                        paths['model_config'] / 'new.ninfer', paths['source_root'] / 'new.ninfer'):
                with self.subTest(out=out), self.assertRaises(ValueError):
                    tool.validate_paths({**paths, 'out': out})
            with mock.patch.object(Path, 'is_symlink', return_value=True), self.assertRaises(ValueError):
                tool.validate_paths(paths)


    def test_pinned_converter_and_reader_sources_are_required(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'verify_source'), 'source pin verification missing')
        self.assertEqual(len(tool.PINNED_FILES), 6)
        root = Path('/synthetic/engine')
        with mock.patch.object(tool, 'source_hash', side_effect=lambda path: tool.PINNED_FILES[path.relative_to(root).as_posix()]):
            self.assertEqual(tool.verify_source(root), dict(tool.PINNED_FILES))
        with mock.patch.object(tool, 'source_hash', return_value='0' * 64):
            with self.assertRaisesRegex(ValueError, 'pinned'):
                tool.verify_source(root)
        with mock.patch.object(tool, 'source_hash', side_effect=FileNotFoundError):
            with self.assertRaisesRegex(ValueError, 'source'):
                tool.verify_source(root)
        payload = b'synthetic-local-input'
        with mock.patch.object(Path, 'open', return_value=io.BytesIO(payload)):
            self.assertEqual(tool.hash_file(root / 'fixture'), hashlib.sha256(payload).hexdigest())


    def test_metadata_and_original_template_match_baseline_before_conversion(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'matched_metadata'), 'metadata preflight missing')
        baseline = SyntheticArtifact()
        config_root = Path('/synthetic/metadata')
        config = {'text_config': {'hidden_size': 256, 'vocab_size': 4}}
        expected = hashlib.sha256(b'synthetic-template').hexdigest()
        with mock.patch.object(Path, 'open', side_effect=lambda *a, **k: io.StringIO(json.dumps(config))), \
             mock.patch.object(Path, 'is_file', return_value=True), \
             mock.patch.object(Path, 'is_symlink', return_value=False), \
             mock.patch.object(tool, 'hash_file', return_value=expected):
            self.assertEqual(tool.matched_metadata(config_root, baseline), config_root / 'chat_template.jinja')
            with mock.patch.object(tool, 'hash_file', return_value='0' * 64):
                with self.assertRaisesRegex(ValueError, 'template'):
                    tool.matched_metadata(config_root, baseline)
            config['text_config']['vocab_size'] = 5
            with self.assertRaisesRegex(ValueError, 'geometry'):
                tool.matched_metadata(config_root, baseline)


    def test_source_pin_accepts_windows_line_endings_without_weakening_content_pin(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'source_hash'), 'portable source hashing missing')
        root = Path('/synthetic/engine')
        canonical = b'# synthetic fixture\nvalue = 1\n'
        expected = hashlib.sha256(canonical).hexdigest()
        pins = {'tools/convert/__main__.py': expected}
        def opened(*args, **kwargs):
            return io.TextIOWrapper(io.BytesIO(canonical.replace(b'\n', b'\r\n')), encoding='utf-8', newline=None)
        with mock.patch.object(tool, 'PINNED_FILES', pins), mock.patch.object(Path, 'open', side_effect=opened):
            self.assertEqual(tool.verify_source(root), pins)
        with mock.patch.object(Path, 'open', return_value=io.StringIO('changed\n')):
            self.assertNotEqual(tool.source_hash(root / 'fixture'), expected)


class ReaderTests(unittest.TestCase):
    def test_reader_is_loaded_only_on_demand_from_installed_engine_directory(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'installed_reader'), 'installed-reader adapter missing')
        root = Path('/synthetic/engine')
        def fake_import(name):
            package = sys.modules[name.rsplit('.', 1)[0]]
            self.assertEqual(package.__path__, [str(root / 'tools/artifact')])
            self.assertTrue(sys.dont_write_bytecode)
            return SimpleNamespace(Artifact=SyntheticArtifact)
        modules_before = set(sys.modules)
        with mock.patch('importlib.import_module', side_effect=fake_import):
            with tool.installed_reader(root) as reader:
                self.assertIs(reader, SyntheticArtifact)
        self.assertFalse(any(name.startswith('_proposal_engine_artifact_')
                             for name in set(sys.modules) - modules_before))
        with mock.patch('importlib.import_module', side_effect=ModuleNotFoundError('synthetic incomplete engine')):
            with self.assertRaisesRegex(ValueError, 'reader'):
                with tool.installed_reader(root):
                    self.fail('incomplete reader admitted')


class ExecutionTests(unittest.TestCase):
    def test_explicit_run_dispatches_local_paths_and_prints_only_receipt(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'prepare_candidate'), 'opt-in execution path missing')
        paths = {name: Path('/synthetic') / name for name in
                 ('source_root', 'deployment_root', 'model_config', 'gguf', 'baseline', 'out', 'python')}
        argv = ['--run', '--proposal-rows', '65536']
        for name, value in paths.items():
            argv.extend(['--' + name.replace('_', '-'), str(value)])
        receipt = {'status': 'synthetic-test-only', 'additional_encoded_bytes': 178520064}
        with mock.patch.object(tool, 'prepare_candidate', return_value=receipt) as prepare:
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                self.assertEqual(tool.main(argv), 0)
            prepare.assert_called_once_with(paths, proposal_rows=65536)
            self.assertEqual(json.loads(output.getvalue()), receipt)
        with mock.patch.object(tool, 'prepare_candidate', side_effect=ValueError('unsafe output')):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tool.main(argv), 2)
        with mock.patch.object(tool, 'prepare_candidate', side_effect=AssertionError('not inert')):
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(tool.main(argv[1:]), 0)


    def test_publishes_only_after_real_synthetic_artifact_verification(self):
        tool = load_tool()
        paths = dict(source_root=Path('/synthetic/engine'), deployment_root=Path('/synthetic/deployment'),
            model_config=Path('/synthetic/deployment/metadata'), gguf=Path('/synthetic/deployment/base.gguf'),
            baseline=Path('/synthetic/deployment/base.ninfer'), out=Path('/synthetic/deployment/new.ninfer'),
            python=Path('/synthetic/python'))
        baseline, candidate = SyntheticArtifact(), SyntheticArtifact(True, 'candidate')
        for artifact in (baseline, candidate):
            artifact.directory.files = (SimpleNamespace(path=None),)
            artifact.file_bytes = sum(obj.bytes for obj in artifact.objects) + 4096
        events = []
        @contextlib.contextmanager
        def reader(path):
            events.append(('read', path))
            yield baseline if path == paths['baseline'] else candidate
        def run(argv, **kwargs):
            events.append(('convert', argv))
            self.assertEqual(kwargs['cwd'], str(paths['source_root']))
            self.assertTrue(kwargs['check'])
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
            self.assertIn('--proposal', argv)
            self.assertNotEqual(argv[-1], str(paths['out']), 'must convert into private staging')
        with mock.patch.object(tool, 'validate_paths', side_effect=lambda paths: paths), \
             mock.patch.object(tool, 'verify_source', return_value=dict(tool.PINNED_FILES)), \
             mock.patch.object(tool, 'matched_metadata', return_value=paths['model_config'] / 'chat_template.jinja'), \
             mock.patch.object(tool, 'installed_reader', return_value=contextlib.nullcontext(reader)), \
             mock.patch('subprocess.run', side_effect=run), \
             mock.patch.object(tool, 'hash_file', return_value='a' * 64), \
             mock.patch.object(Path, 'mkdir'), mock.patch.object(Path, 'unlink'), \
             mock.patch.object(Path, 'rmdir') as remove_staging, mock.patch('os.link') as link:
            receipt = tool.prepare_candidate(paths, proposal_rows=2)
            self.assertEqual(receipt['status'], 'verified-exact-rows')
            self.assertEqual(receipt['candidate_file_sha256'], 'a' * 64)
            self.assertEqual(receipt['baseline_file_sha256'], 'a' * 64)
            self.assertEqual(receipt['additional_encoded_bytes'], 280)
            link.assert_called_once()
            self.assertEqual(link.call_args.args[1], paths['out'])
            self.assertIn(('read', paths['out']), events, 'published target must be read back')
            # The real converter emits a conversion sidecar in this owned folder.
            remove_staging.side_effect = OSError(__import__('errno').ENOTEMPTY, 'synthetic conversion sidecar')
            retained = tool.prepare_candidate(paths, proposal_rows=2)
            self.assertTrue(retained['staging_retained'])
            self.assertEqual(retained['status'], 'verified-exact-rows')
            candidate.payloads['candidate/proposal'] = b'X' * 272
            link.reset_mock()
            with self.assertRaisesRegex(ValueError, 'exact row'):
                tool.prepare_candidate(paths, proposal_rows=2)
            link.assert_not_called()


    def test_baseline_admission_precedes_any_conversion_or_staging_writes(self):
        tool = load_tool()
        self.assertTrue(hasattr(tool, 'validate_baseline'), 'baseline preflight missing')
        baseline = SyntheticArtifact()
        self.assertEqual(tool.validate_baseline(baseline, 2).shape, (4, 256))
        paths = {name: Path('/synthetic') / name for name in
                 ('source_root', 'deployment_root', 'model_config', 'gguf', 'baseline', 'out', 'python')}
        @contextlib.contextmanager
        def reader(_):
            yield baseline
        with mock.patch.object(tool, 'validate_paths', side_effect=lambda paths: paths), \
             mock.patch.object(tool, 'verify_source', return_value=dict(tool.PINNED_FILES)), \
             mock.patch.object(tool, 'installed_reader', return_value=contextlib.nullcontext(reader)), \
             mock.patch.object(Path, 'mkdir', side_effect=AssertionError('premature write')), \
             mock.patch('subprocess.run', side_effect=AssertionError('premature conversion')):
            baseline.directory.components['text']['proposal'] = {'domain': 'full'}
            with self.assertRaisesRegex(ValueError, 'baseline'):
                tool.prepare_candidate(paths, proposal_rows=2)
            baseline.directory.components['text'].pop('proposal')
            baseline.by_id['base/head'].shape = (4, 51200000000)
            with self.assertRaisesRegex(ValueError, 'head'):
                tool.prepare_candidate(paths, proposal_rows=2)


if __name__ == '__main__':
    unittest.main()
