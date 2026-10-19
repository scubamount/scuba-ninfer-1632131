"""Configuration is read without starting an engine or contacting a provider."""
import json
import os
from pathlib import Path

from .backends import context_size, engine_kind, model_id


def validate_profile(profile):
    p = profile['parameters']
    context = context_size(profile)
    model_id(profile)
    if engine_kind(profile) == 'llama.cpp':
        if any(flag in p for flag in ('--max-context', '--max-concurrency', '--model-id',
                                     '--kv-capacity', '--kv-dtype', '--cuda-memory-policy',
                                     '--device-profile-path')):
            raise ValueError('NInfer flags are not valid for llama.cpp')
        if not 8192 <= context <= 131072:
            raise ValueError('Llama context must be between 8192 and 131072')
        required = {'--gpu-layers': 'all', '--parallel': '1', '--flash-attn': 'on',
                    '--no-context-shift': None}
        cache = (p.get('--cache-type-k'), p.get('--cache-type-v'))
        if (any(flag not in p or p[flag] != value for flag, value in required.items())
                or cache not in (('q4_0', 'q4_0'), ('f16', 'f16'))):
            raise ValueError('Llama requires full GPU, single parallel slot, flash attention, matched q4_0 or f16 KV and no context shift')
        if p.get('--host', '127.0.0.1') != '127.0.0.1':
            raise ValueError('Only a loopback listener is allowed')
    else:
        if not 16384 <= context <= 262144 or p.get('--kv-capacity') != str(context):
            raise ValueError('Production profile requires fixed matching context/capacity within the supported range; validation is not qualification')
        if p.get('--cuda-memory-policy') != 'strict-512-64':
            raise ValueError('GPU-only strict residency and 512MiB reserve are required')
        if p.get('--kv-dtype') != 'rk4v4-e8':
            raise ValueError('KV precision differs from the approved profile')



def validate_config(config):
    if config.get('host') != '127.0.0.1':
        raise ValueError('Only a loopback listener is allowed')
    for key in ('port','backend_port'):
        if type(config.get(key)) is not int or not 1024 <= config[key] <= 65535:
            raise ValueError('Invalid port: '+key)
    if config['port'] == config['backend_port']:
        raise ValueError('Frontend and backend ports must differ')
    for key in ('idle_seconds','startup_timeout_seconds','queue_timeout_seconds','backend_timeout_seconds'):
        if not isinstance(config.get(key),(int,float)) or not 0 < config[key] <= 7200:
            raise ValueError('Invalid positive bounded timeout: '+key)
    if type(config.get('max_pending')) is not int or not 0 <= config['max_pending'] <= 16:
        raise ValueError('Invalid queue bound')
    if type(config.get('max_request_bytes')) is not int or not 1024 <= config['max_request_bytes'] <= 32*1024**2:
        raise ValueError('Invalid request-body bound')


def load_config(path, profile_override=None):
    path=Path(path).resolve()
    repo=path.parent.parent
    config=json.loads(path.read_text(encoding='utf-8-sig'))
    validate_config(config)
    deployment=Path(os.path.expandvars(os.environ.get('LOCAL_PROVIDER_DEPLOYMENT_ROOT',config['deployment_root']))).expanduser().resolve()
    if not deployment.is_dir():
        raise ValueError('Deployment root absent; configure LOCAL_PROVIDER_DEPLOYMENT_ROOT or deployment_root')
    profile_path=Path(profile_override or config['profile'])
    if not profile_path.is_absolute(): profile_path=repo/profile_path
    profile=json.loads(profile_path.read_text(encoding='utf-8-sig'))
    validate_profile(profile)
    models = {model_id(profile): {'profile': profile, 'deployment_root': str(deployment)}}
    from .context_settings import apply_settings, fingerprint
    sources = {model_id(profile): {'path':str(profile_path.absolute()), 'sha256':fingerprint(profile)}}
    additional = config.get('additional_models', [])
    if not isinstance(additional, list):
        raise ValueError('additional_models must be a list')
    for entry in additional:
        relative = Path(entry['profile'])
        candidate = (repo / relative).resolve()
        if relative.is_absolute() or not candidate.is_relative_to(repo):
            raise ValueError('Additional profile must be repo-relative')
        extra = json.loads(candidate.read_text(encoding='utf-8-sig'))
        validate_profile(extra)
        extra_root = Path(os.path.expandvars(entry['deployment_root'])).expanduser().resolve()
        if not extra_root.is_dir():
            raise ValueError('Additional deployment root absent')
        identifier = model_id(extra)
        if identifier in models:
            raise ValueError('Duplicate model id')
        models[identifier] = {'profile': extra, 'deployment_root': str(extra_root)}
        sources[identifier] = {'path':str(repo / relative), 'sha256':fingerprint(extra)}
    modified, digest = apply_settings(models, sources, repo / 'state')
    profile = models[model_id(profile)]['profile']
    config['_context_sources'] = sources
    config['_context_modified'] = modified
    config['_context_store_sha256'] = digest
    config['_models'] = models
    config['_repo_root']=str(repo)
    config['_profile_path']=str(profile_path.resolve())
    return config,profile,deployment,repo/'state'
