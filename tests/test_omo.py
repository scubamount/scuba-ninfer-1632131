"""Credential-safe registry tests; every credential-like value is a dummy fixture."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from local_provider import omo


class EntryTests(unittest.TestCase):
    def test_native_entry_has_explicit_compatibility_and_limits(self):
        entry = omo.make_entry("http://127.0.0.1:18000/v1", "fixture-model", 131072)
        self.assertEqual(entry["baseUrl"], "http://127.0.0.1:18000/v1")
        self.assertEqual(entry["api"], "openai-completions")
        self.assertEqual(entry["apiKey"], "local-no-auth")
        self.assertIs(entry["authHeader"], False)
        self.assertEqual(entry["compat"], {
            "supportsStore": False, "supportsDeveloperRole": False,
            "supportsReasoningEffort": True, "supportsUsageInStreaming": True,
            "supportsForcedToolChoice": False,
            "maxTokensField": "max_tokens", "thinkingFormat": "reasoning_effort",
        })
        model = entry["models"][0]
        self.assertEqual(model["id"], "fixture-model")
        self.assertEqual(model["contextWindow"], 131072)
        self.assertEqual(model["maxTokens"], 8192)
        self.assertEqual(model["defaultThinkingLevel"], "low")
        self.assertEqual(model["input"], ["text"])
        self.assertIs(model["reasoning"], True)
        self.assertEqual(model["cost"], dict(input=0, output=0, cacheRead=0, cacheWrite=0))


    def test_llama_entry_registers_without_claiming_effort_control(self):
        entry = omo.make_entry('http://127.0.0.1:18081/v1', 'fixture-llama',
                               32768, engine='llama.cpp')
        self.assertEqual(entry['models'][0]['name'], 'Local llama.cpp (fixture-llama)')
        self.assertIs(entry['models'][0]['reasoning'], True)
        self.assertIs(entry['compat']['supportsReasoningEffort'], False)
        self.assertIs(entry['compat']['supportsForcedToolChoice'], False)
        with tempfile.TemporaryDirectory() as directory:
            agent = Path(directory) / '.omo' / 'agent'
            agent.mkdir(parents=True)
            path = agent / 'models.json'
            before = b'{ "defaults" : {"model":"unchanged"}, "providers" : {"fixture-other":{"apiKey":"DUMMY_FIXTURE"}} }\n'
            path.write_bytes(before)
            receipt = omo.register(path, entry, provider_name='local-llama')
            encoded = json.dumps(entry, ensure_ascii=False, separators=(',', ':')).encode()
            at = before.index(b'} }')
            self.assertEqual(path.read_bytes(), before[:at] + b',"local-llama":' + encoded + before[at:])
            self.assertEqual(receipt['provider'], 'local-llama')
            self.assertFalse(omo.register(path, entry, provider_name='local-llama')['changed'])

    def test_profile_display_name_preserves_retrieval_warning(self):
        label='LFM2.5 131K — retrieval warning; use 64K for tested recall'
        entry=omo.make_entry('http://127.0.0.1:18081/v1','fixture-llama',131072,
                             engine='llama.cpp',model_name=label)
        self.assertEqual(entry['models'][0]['name'],label)
        with tempfile.TemporaryDirectory() as directory:
            agent=Path(directory)/'.omo'/'agent';agent.mkdir(parents=True)
            path=agent/'models.json'
            omo.register(path,entry,provider_name='local-llama')
            actual=json.loads(path.read_text())['providers']['local-llama']
            self.assertEqual(actual,entry)
            self.assertFalse(omo.register(path,entry,provider_name='local-llama')['changed'])
        for invalid in ('', 'bad\nname', True):
            with self.subTest(invalid=repr(invalid)),self.assertRaises(ValueError):
                omo.make_entry('http://127.0.0.1:18081/v1','fixture',131072,
                               engine='llama.cpp',model_name=invalid)

    def test_rejects_remote_authenticated_or_nonexact_urls(self):
        urls = ["https://127.0.0.1:18000/v1", "http://example.invalid:18000/v1",
                "http://0.0.0.0:18000/v1", "http://127.0.0.1/v1",
                "http://user:fixture@127.0.0.1:18000/v1",
                "http://127.0.0.1:18000/v1/", "http://127.0.0.1:18000/v1?x=1",
                "http://127.0.0.1:18000/v1?", "http://127.0.0.1:18000/v1#",
                " http://127.0.0.1:18000/v1", "http://127.0.0.1:0/v1"]
        for url in urls:
            with self.subTest(url=url), self.assertRaises(ValueError):
                omo.make_entry(url, "fixture-model", 131072)

    def test_loopback_ipv6_and_explicit_output_reserve(self):
        entry = omo.make_entry("http://[::1]:18000/v1", "fixture/model:exact", 32768, 4096)
        self.assertEqual(entry["baseUrl"], "http://[::1]:18000/v1")
        self.assertEqual(entry["models"][0]["id"], "fixture/model:exact")
        self.assertEqual(entry["models"][0]["maxTokens"], 4096)

    def test_invalid_limits_or_model_identifier_refuse(self):
        for context, output in [(True, 1), (131072, True), (8191, 8192),
                                (0, 1), (131072, 0), (131072.0, 8192)]:
            with self.subTest(context=context, output=output), self.assertRaises(ValueError):
                omo.make_entry("http://127.0.0.1:18000/v1", "fixture", context, output)
        for model in ["", " model", "model ", "model\n", None]:
            with self.subTest(model=model), self.assertRaises(ValueError):
                omo.make_entry("http://127.0.0.1:18000/v1", model, 131072)


class RegistrationCLITests(unittest.TestCase):
    def test_distinct_llama_profiles_register_warning_and_fallback(self):
        import contextlib,io
        from local_provider import __main__ as cli
        primary={'engineType':'llama.cpp','name':'LFM 131K — retrieval warning',
                 'parameters':{'--alias':'lfm','--ctx-size':'131072'}}
        fallback={'engineType':'llama.cpp','name':'LFM 64K fallback',
                  'omoProvider':'local-llama-64k',
                  'parameters':{'--alias':'lfm-64k','--ctx-size':'65536'}}
        config={'port':18081,'_models':{'lfm':{'profile':primary},'lfm-64k':{'profile':fallback}}}
        with tempfile.TemporaryDirectory() as directory:
            home=Path(directory);agent=home/'.omo'/'agent';agent.mkdir(parents=True)
            path=agent/'models.json';path.write_text('{"providers":{},"defaults":{"model":"keep"}}')
            with mock.patch.object(cli,'load_config',return_value=(config,primary,None,None)), \
                 mock.patch.object(Path,'home',return_value=home), \
                 mock.patch('sys.argv',['local_provider','register-omo']), \
                 contextlib.redirect_stdout(io.StringIO()):
                cli.main()
            actual=json.loads(path.read_text());self.assertEqual(actual['defaults'],{'model':'keep'})
            providers=actual['providers'];self.assertEqual(set(providers),{'local-llama','local-llama-64k'})
            self.assertEqual(providers['local-llama']['models'][0]['name'],primary['name'])
            self.assertEqual(providers['local-llama']['models'][0]['contextWindow'],131072)
            self.assertEqual(providers['local-llama-64k']['models'][0]['id'],'lfm-64k')
            self.assertEqual(providers['local-llama-64k']['models'][0]['contextWindow'],65536)

    def test_registers_each_catalog_model_without_changing_other_registry_bytes(self):
        import contextlib
        import io
        from local_provider import __main__ as cli
        swift = {'parameters':{'--model-id':'fixture-swift', '--max-context':'131072'}}
        llama = {'engineType':'llama.cpp', 'parameters':{
            '--alias':'fixture-llama', '--ctx-size':'32768'}}
        config = {'port':18081, '_models':{
            'fixture-swift':{'profile':swift, 'deployment_root':'/fixture/ninfer'},
            'fixture-llama':{'profile':llama, 'deployment_root':'/fixture/llama'}}}
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            agent = home / '.omo' / 'agent'; agent.mkdir(parents=True)
            path = agent / 'models.json'
            before = b'{ "defaults" : {"model":"keep"}, "providers" : {"other":{"apiKey":"DUMMY_FIXTURE"}} }\n'
            path.write_bytes(before)
            output = io.StringIO()
            with mock.patch.object(cli, 'load_config', return_value=(config,swift,None,None)), \
                    mock.patch.object(Path, 'home', return_value=home), \
                    mock.patch('sys.argv', ['local_provider','register-omo']), \
                    contextlib.redirect_stdout(output):
                cli.main()
            providers = json.loads(path.read_bytes())['providers']
            self.assertEqual(set(providers), {'other','local-ninfer','local-llama'})
            self.assertEqual(providers['local-ninfer'], omo.make_entry(
                'http://127.0.0.1:18081/v1','fixture-swift',131072))
            self.assertIs(providers['local-llama']['compat']['supportsReasoningEffort'],False)
            self.assertEqual(providers['local-llama']['models'][0]['id'],'fixture-llama')
            self.assertEqual(providers['local-llama']['baseUrl'],'http://127.0.0.1:18081/v1')
            prefix, suffix = before.split(b'} }')
            self.assertTrue(path.read_bytes().startswith(prefix))
            self.assertTrue(path.read_bytes().endswith(b'} }' + suffix))
            receipts = json.loads(output.getvalue())['registrations']
            self.assertEqual([r['provider'] for r in receipts], ['local-ninfer','local-llama'])
            self.assertNotIn('DUMMY_FIXTURE',output.getvalue())
            self.assertEqual(sorted(p.name for p in agent.iterdir()), ['models.json'])


class RegistryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.agent = Path(self.temp.name) / ".omo" / "agent"
        self.agent.mkdir(parents=True)
        self.path = self.agent / "models.json"
        self.entry = omo.make_entry("http://127.0.0.1:18000/v1", "fixture-model", 131072)

    def test_insertion_preserves_unrelated_bytes_and_safe_receipt(self):
        before = (b'{\r\n "defaults" : {"model":"unchanged"}, "providers" : {\n'
                  b' "fixture-other" : {"apiKey":"DUMMY_FIXTURE_NOT_A_REAL_KEY",'
                  b'"nested":["},\\\"",{}]}   \n }, "tail":true\r\n}\n')
        self.path.write_bytes(before)
        receipt = omo.register(self.path, self.entry)
        after = self.path.read_bytes()
        encoded = json.dumps(self.entry, ensure_ascii=False, separators=(",", ":")).encode()
        insertion = b',"local-ninfer":' + encoded
        at = before.index(b' }, "tail"') + 1
        self.assertEqual(after, before[:at] + insertion + before[at:])
        self.assertEqual(receipt, {
            "before_sha256": hashlib.sha256(before).hexdigest(),
            "after_sha256": hashlib.sha256(after).hexdigest(),
            "provider": "local-ninfer", "model": "fixture-model",
            "context": 131072, "changed": True,
        })
        self.assertNotIn("DUMMY_FIXTURE", json.dumps(receipt))
        self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_missing_registry_created_only_in_existing_agent_directory(self):
        receipt = omo.register(self.path, self.entry)
        self.assertTrue(receipt["changed"])
        self.assertIsNone(receipt["before_sha256"])
        self.assertEqual(json.loads(self.path.read_bytes()), {"providers": {"local-ninfer": self.entry}})
        self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_owned_update_replaces_only_its_value_and_is_idempotent(self):
        old = omo.make_entry(self.entry["baseUrl"], "fixture-model", 65536)
        encoded = json.dumps(old, indent=3).encode()
        prefix = b'\xef\xbb\xbf{ "note":"caf\xc3\xa9 \\u2603", "providers": { "local-ninfer" : '
        suffix = b' , "fixture-other":{"apiKey":"DUMMY_FIXTURE_NOT_A_REAL_KEY"} } }\r\n'
        before = prefix + encoded + suffix
        self.path.write_bytes(before)
        inode = self.path.stat().st_ino
        receipt = omo.register(self.path, self.entry)
        expected = prefix + json.dumps(self.entry, ensure_ascii=False, separators=(",", ":")).encode() + suffix
        self.assertEqual(self.path.read_bytes(), expected)
        self.assertTrue(receipt["changed"])
        self.assertEqual(self.path.stat().st_ino, inode)
        with mock.patch.object(omo, "_write", side_effect=AssertionError("idempotent write")):
            again = omo.register(self.path, self.entry)
        self.assertFalse(again["changed"])
        self.assertEqual(again["before_sha256"], again["after_sha256"])
        self.assertEqual(self.path.read_bytes(), expected)

    def test_conflicting_entries_refuse_without_touching_any_bytes(self):
        variants = [None, {}, {"models": []}]
        for field, value in [("baseUrl", "http://127.0.0.1:18001/v1"),
                             ("api", "other"), ("apiKey", "DUMMY_FIXTURE_OTHER_KEY"),
                             ("authHeader", True), ("authHeader", 0)]:
            item = json.loads(json.dumps(self.entry))
            item[field] = value
            variants.append(item)
        wrong_model = json.loads(json.dumps(self.entry))
        wrong_model["models"][0]["id"] = "other-fixture-model"
        variants.append(wrong_model)
        multiple = json.loads(json.dumps(self.entry))
        multiple["models"].append(dict(multiple["models"][0]))
        variants.append(multiple)
        for item in variants:
            with self.subTest(item_type=type(item).__name__):
                before = json.dumps({"providers": {"local-ninfer": item}}).encode()
                self.path.write_bytes(before)
                with self.assertRaises(omo.RegistrationError) as error:
                    omo.register(self.path, self.entry)
                self.assertNotIn("DUMMY_FIXTURE", str(error.exception))
                self.assertEqual(self.path.read_bytes(), before)

    def test_malformed_nonobject_duplicate_and_nonstandard_documents_fail_closed(self):
        fixtures = [b'', b'[]', b'null', b'{"providers":[]}', b'{"providers":null}',
                    b'{"providers":{', b'{"apiKey":"DUMMY_FIXTURE_NOT_A_REAL_KEY",}',
                    b'{"providers":{},"providers":{}}',
                    b'{"providers":{"x":{},"x":{}}}',
                    b'{"providers":{"x":{},"\\u0078":{}}}',
                    b'{"providers":{},"nested":{"key":1,"key":2}}',
                    b'{"providers":{},"value":NaN}', b'\xff', b'{} trailing']
        for before in fixtures:
            with self.subTest(fixture_index=fixtures.index(before)):
                self.path.write_bytes(before)
                with self.assertRaises(omo.RegistrationError) as error:
                    omo.register(self.path, self.entry)
                self.assertNotIn("DUMMY_FIXTURE", str(error.exception))
                self.assertEqual(self.path.read_bytes(), before)
                self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_equivalent_numeric_auth_flag_is_not_an_owned_provider(self):
        existing = json.loads(json.dumps(self.entry))
        existing["authHeader"] = 0
        before = json.dumps({"providers": {"local-ninfer": existing}}).encode()
        self.path.write_bytes(before)
        with self.assertRaises(omo.RegistrationError):
            omo.register(self.path, self.entry)
        self.assertEqual(self.path.read_bytes(), before)

    def test_partial_write_failure_restores_same_inode_without_backup(self):
        before = b'{ "providers": {"fixture-other":{"apiKey":"DUMMY_FIXTURE_NOT_A_REAL_KEY"}} }\n'
        self.path.write_bytes(before)
        self.path.chmod(0o640)
        inode = self.path.stat().st_ino
        real_write = os.write
        calls = 0

        def fail_second_write(fd, data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_write(fd, data[:7])
            if calls == 2:
                raise OSError("DUMMY_FIXTURE_ERROR_MUST_NOT_LEAK")
            return real_write(fd, data)

        with mock.patch.object(omo.os, "write", side_effect=fail_second_write):
            with self.assertRaisesRegex(omo.RegistrationError, "original bytes restored") as error:
                omo.register(self.path, self.entry)
        self.assertNotIn("DUMMY_FIXTURE", str(error.exception))
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(self.path.stat().st_ino, inode)
        if os.name != "nt":
            self.assertEqual(self.path.stat().st_mode & 0o777, 0o640)
        self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_fsync_failure_rolls_back_original_bytes(self):
        before = b'{"providers":{}}'
        self.path.write_bytes(before)
        real_fsync = os.fsync
        calls = 0

        def fail_first_sync(fd):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("fixture-fsync-failure")
            return real_fsync(fd)

        with mock.patch.object(omo.os, "fsync", side_effect=fail_first_sync):
            with self.assertRaisesRegex(omo.RegistrationError, "original bytes restored"):
                omo.register(self.path, self.entry)
        self.assertEqual(self.path.read_bytes(), before)

    def test_failed_new_file_write_leaves_no_registry_or_sidecar(self):
        real_write = os.write
        calls = 0

        def fail_second_write(fd, data):
            nonlocal calls
            calls += 1
            if calls == 1:
                return real_write(fd, data[:9])
            raise OSError("fixture-write-failure")

        with mock.patch.object(omo.os, "write", side_effect=fail_second_write):
            with self.assertRaises(omo.RegistrationError):
                omo.register(self.path, self.entry)
        self.assertFalse(self.path.exists())
        self.assertEqual(list(self.agent.iterdir()), [])

    def test_rollback_failure_is_explicit_and_has_no_backup(self):
        before = b'{"providers":{}}'
        self.path.write_bytes(before)
        with mock.patch.object(omo, "_write", side_effect=OSError("fixture-failure")):
            with self.assertRaisesRegex(omo.RegistrationError, "rollback failed"):
                omo.register(self.path, self.entry)
        self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_short_writes_complete_successfully(self):
        self.path.write_bytes(b'{"providers":{}}')
        real_write = os.write
        with mock.patch.object(omo.os, "write", side_effect=lambda fd, data: real_write(fd, data[:11])):
            receipt = omo.register(self.path, self.entry)
        self.assertTrue(receipt["changed"])
        self.assertEqual(json.loads(self.path.read_bytes())["providers"]["local-ninfer"], self.entry)

    @unittest.skipIf(os.name == "nt", "Windows byte-range locks prevent concurrent writes")
    def test_preimage_change_refuses_without_overwriting_concurrent_bytes(self):
        self.path.write_bytes(b'{"providers":{}}')
        concurrent = b'{"providers":{},"fixture-concurrent":true}'
        real_read = omo._read
        calls = 0

        def change_before_check(fd):
            nonlocal calls
            calls += 1
            if calls == 2:
                self.path.write_bytes(concurrent)
            return real_read(fd)

        with mock.patch.object(omo, "_read", side_effect=change_before_check):
            with self.assertRaisesRegex(omo.RegistrationError, "changed before write"):
                omo.register(self.path, self.entry)
        self.assertEqual(self.path.read_bytes(), concurrent)

    @unittest.skipIf(os.name == "nt", "Windows open handles prevent path replacement")
    def test_replaced_path_refuses_without_modifying_replacement(self):
        self.path.write_bytes(b'{"providers":{}}')
        concurrent = b'{"fixture-replacement":true}'
        real_splice = omo._splice

        def replace_during_prepare(*args):
            result = real_splice(*args)
            self.path.unlink()
            self.path.write_bytes(concurrent)
            return result

        with mock.patch.object(omo, "_splice", side_effect=replace_during_prepare):
            with self.assertRaisesRegex(omo.RegistrationError, "changed before write"):
                omo.register(self.path, self.entry)
        self.assertEqual(self.path.read_bytes(), concurrent)

    def test_lock_refusal_is_nonmutating(self):
        before = b'{"providers":{}}'
        self.path.write_bytes(before)
        with mock.patch.object(omo, "_lock", side_effect=OSError("fixture-locked")):
            with self.assertRaises(omo.RegistrationError):
                omo.register(self.path, self.entry)
        self.assertEqual(self.path.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.agent.iterdir()), ["models.json"])

    def test_missing_parent_or_non_agent_creation_refuses_without_mkdir(self):
        other = Path(self.temp.name) / "other"
        other.mkdir()
        for path in [other / "models.json", self.agent / "missing" / "models.json"]:
            with self.subTest(path=path.name), self.assertRaises(omo.RegistrationError):
                omo.register(path, self.entry)
            self.assertFalse(path.exists())
        self.assertFalse((self.agent / "missing").exists())

    def test_unrelated_filename_is_refused(self):
        path = self.agent / "auth.json"
        before = b'{"fixture":"DUMMY_FIXTURE_NOT_A_REAL_KEY"}'
        path.write_bytes(before)
        with self.assertRaises(omo.RegistrationError):
            omo.register(path, self.entry)
        self.assertEqual(path.read_bytes(), before)

    def test_symlinks_are_refused(self):
        target = self.agent / "fixture-other.json"
        before = b'{"providers":{}}'
        target.write_bytes(before)
        try:
            self.path.symlink_to(target)
        except OSError:
            if os.name == "nt":
                self.skipTest("Windows symlink privilege is unavailable")
            raise
        with self.assertRaises(omo.RegistrationError):
            omo.register(self.path, self.entry)
        self.assertEqual(target.read_bytes(), before)

    def test_hardlinks_are_refused(self):
        target = self.agent / "fixture-other.json"
        before = b'{"providers":{}}'
        target.write_bytes(before)
        os.link(target, self.path)
        with self.assertRaises(omo.RegistrationError):
            omo.register(self.path, self.entry)
        self.assertEqual(target.read_bytes(), before)

    def test_only_new_provider_entry_is_serialized(self):
        before = b'{"providers":{"fixture-other":{"apiKey":"DUMMY_FIXTURE_NOT_A_REAL_KEY"}}}'
        self.path.write_bytes(before)
        real_dumps = json.dumps

        def only_proposed(value, **kwargs):
            if isinstance(value, dict):
                self.assertEqual(value, self.entry, "Attempted to serialize existing registry data")
            return real_dumps(value, **kwargs)

        with mock.patch.object(omo.json, "dumps", side_effect=only_proposed):
            omo.register(self.path, self.entry)
        self.assertIn(b'DUMMY_FIXTURE_NOT_A_REAL_KEY', self.path.read_bytes())

    def test_noncanonical_or_authenticated_proposed_entries_are_refused(self):
        variants = [{}, None]
        for key, value in [("apiKey", "DUMMY_FIXTURE_NOT_A_REAL_KEY"),
                           ("authHeader", True), ("authHeader", 0), ("extra", "fixture")]:
            entry = json.loads(json.dumps(self.entry))
            entry[key] = value
            variants.append(entry)
        for entry in variants:
            with self.subTest(entry_type=type(entry).__name__), self.assertRaises(omo.RegistrationError):
                omo.register(self.path, entry)
            self.assertFalse(self.path.exists())

    def test_unicode_bom_and_escaped_provider_key_are_preserved(self):
        self.entry = omo.make_entry(self.entry["baseUrl"], "fixture-\u96ea", 131072)
        before = b'\xef\xbb\xbf{ "label":"\xe9\x9b\xaa", "provi\\u0064ers": { \n } }\n'
        self.path.write_bytes(before)
        omo.register(self.path, self.entry)
        encoded = json.dumps(self.entry, ensure_ascii=False, separators=(",", ":")).encode()
        at = before.index(b' } }') + 1
        self.assertEqual(self.path.read_bytes(), before[:at] + b'"local-ninfer":' + encoded + before[at:])

    def test_failed_new_file_closes_handle_before_unlink(self):
        real_open, real_unlink = os.open, Path.unlink
        opened = []

        def record_open(path, flags, *args):
            fd = real_open(path, flags, *args)
            opened.append(fd)
            return fd

        def require_closed(path, *args, **kwargs):
            if path == self.path:
                try:
                    os.fstat(opened[-1])
                except OSError:
                    pass
                else:
                    raise PermissionError("fixture-Windows-delete-sharing")
            return real_unlink(path, *args, **kwargs)

        real_write = omo._write

        def fail_nonempty(fd, data):
            if data:
                raise OSError("fixture-write-failure")
            return real_write(fd, data)

        with mock.patch.object(omo.os, "open", side_effect=record_open), \
                mock.patch.object(Path, "unlink", new=require_closed), \
                mock.patch.object(omo, "_write", side_effect=fail_nonempty):
            with self.assertRaises(omo.RegistrationError):
                omo.register(self.path, self.entry)
        self.assertFalse(self.path.exists())

    @unittest.skipIf(os.name == "nt", "Windows open handles prevent path replacement")
    def test_new_path_removed_during_preparation_keeps_safe_failure(self):
        real_read = omo._read
        calls = 0

        def remove_after_first_read(fd):
            nonlocal calls
            calls += 1
            result = real_read(fd)
            if calls == 1:
                self.path.unlink()
            return result

        with mock.patch.object(omo, "_read", side_effect=remove_after_first_read):
            with self.assertRaises(omo.RegistrationError):
                omo.register(self.path, self.entry)
        self.assertFalse(self.path.exists())

    def test_absent_providers_splices_root_without_reformatting(self):
        before = b'{ "route" : [1, {"x":"}"}] \n}\n'
        self.path.write_bytes(before)
        omo.register(self.path, self.entry)
        after = self.path.read_bytes()
        self.assertTrue(after.startswith(before[:before.rindex(b"}")]))
        self.assertTrue(after.endswith(b'}\n'))
        self.assertEqual(json.loads(after)["route"], [1, {"x": "}"}])


if __name__ == "__main__":
    unittest.main()
