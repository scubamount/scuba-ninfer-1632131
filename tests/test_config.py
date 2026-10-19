import json
from pathlib import Path
import tempfile
import unittest

class ConfigTests(unittest.TestCase):
    def test_config_paths_are_repo_relative_and_fixed_capacity_is_required(self):
        from local_provider.config import load_config
        scratch=Path(__file__).resolve().parents[1]/'state'/'test-temp'
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory).resolve();(root/'config').mkdir();(root/'profiles').mkdir();assets=root/'assets';assets.mkdir()
            profile={'modelPath':'model.ninfer','enginePath':'engine.exe','parameters':{'--model-id':'fixture','--max-context':'131072','--kv-capacity':'131072','--kv-dtype':'rk4v4-e8','--cuda-memory-policy':'strict-512-64'},'environment':{}}
            (root/'profiles/model.json').write_text(json.dumps(profile))
            cfg={'deployment_root':str(assets),'profile':'profiles/model.json','host':'127.0.0.1','port':18081,'backend_port':18082,'idle_seconds':300,'startup_timeout_seconds':120,'queue_timeout_seconds':1200,'backend_timeout_seconds':900,'max_pending':8,'max_request_bytes':8388608}
            path=root/'config/provider.json';path.write_text(json.dumps(cfg))
            config,actual,deployment,state=load_config(path)
            self.assertEqual(actual,profile);self.assertEqual(deployment,assets);self.assertEqual(state,root/'state')
            profile['parameters']['--kv-capacity']='auto';(root/'profiles/model.json').write_text(json.dumps(profile))
            with self.assertRaisesRegex(ValueError,'capacity'):load_config(path)
    def test_additional_llama_profile_has_separate_root_and_strict_contract(self):
        from local_provider.config import load_config
        scratch=Path(__file__).resolve().parents[1]/'state'/'test-temp'
        scratch.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as directory:
            root=Path(directory).resolve()
            (root/'config').mkdir(); (root/'profiles').mkdir()
            assets=root/'assets'; assets.mkdir()
            llama_assets=root/'llama-assets'; llama_assets.mkdir()
            swift={'parameters':{'--model-id':'swift','--max-context':'131072','--kv-capacity':'131072','--kv-dtype':'rk4v4-e8','--cuda-memory-policy':'strict-512-64'}}
            llama={'engineType':'llama.cpp','modelPath':'model.gguf','enginePath':'llama-server',
                   'parameters':{'--alias':'llama','--ctx-size':'32768','--gpu-layers':'all',
                                 '--parallel':'1','--flash-attn':'on','--cache-type-k':'q4_0',
                                 '--cache-type-v':'q4_0','--no-context-shift':None}}
            (root/'profiles/swift.json').write_text(json.dumps(swift))
            llama_path=root/'profiles/llama.json'; llama_path.write_text(json.dumps(llama))
            cfg={'deployment_root':str(assets),'profile':'profiles/swift.json','host':'127.0.0.1','port':18081,'backend_port':18082,'idle_seconds':300,'startup_timeout_seconds':120,'queue_timeout_seconds':1200,'backend_timeout_seconds':900,'max_pending':8,'max_request_bytes':8388608,
                 'additional_models':[{'profile':'profiles/llama.json','deployment_root':str(llama_assets)}]}
            path=root/'config/provider.json'; path.write_text(json.dumps(cfg))
            config,profile,deployment,state=load_config(path)
            self.assertEqual(profile,swift)
            self.assertEqual(deployment,assets)
            self.assertEqual(set(config['_models']),{'swift','llama'})
            self.assertEqual(config['_models']['llama'],{'profile':llama,'deployment_root':str(llama_assets)})
            for flag,value in (('--gpu-layers','0'),('--parallel','2'),('--flash-attn','off'),
                               ('--cache-type-k','f16'),('--cache-type-v','f16'),
                               ('--no-context-shift','false'),('--ctx-size','8191'),
                               ('--ctx-size','131073'),('--host','0.0.0.0'),
                               ('--max-context','32768'),('--max-concurrency','1'),
                               ('--model-id','other')):
                with self.subTest(flag=flag,value=value):
                    candidate={**llama,'parameters':{**llama['parameters'],flag:value}}
                    llama_path.write_text(json.dumps(candidate))
                    with self.assertRaises(ValueError): load_config(path)
            for flag in ('--no-context-shift','--parallel'):
                candidate={**llama,'parameters':dict(llama['parameters'])}
                del candidate['parameters'][flag]
                llama_path.write_text(json.dumps(candidate))
                with self.assertRaises(ValueError): load_config(path)
            llama_path.write_text(json.dumps(llama))
            cfg['additional_models'][0]['profile']='../outside.json'
            path.write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'repo'): load_config(path)

    def test_matched_full_precision_llama_cache_is_accepted(self):
        from local_provider.config import validate_profile
        profile={'engineType':'llama.cpp','parameters':{
            '--alias':'lfm-fixture','--ctx-size':'131072','--gpu-layers':'all',
            '--parallel':'1','--flash-attn':'on','--cache-type-k':'f16',
            '--cache-type-v':'f16','--no-context-shift':None}}
        validate_profile(profile)
        for flag,value in (('--cache-type-v','q4_0'),('--gpu-layers','39')):
            candidate={**profile,'parameters':{**profile['parameters'],flag:value}}
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                validate_profile(candidate)

    def test_non_loopback_listener_is_rejected(self):
        from local_provider.config import validate_config
        with self.assertRaisesRegex(ValueError,'loopback'):validate_config({'host':'0.0.0.0'})

if __name__=='__main__':unittest.main()
