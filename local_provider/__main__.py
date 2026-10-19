"""Manual local-provider lifecycle. No inference is run by status or registration."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

from .config import load_config


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def control(config, operation, model=None):
    base=f"http://127.0.0.1:{config['port']}"
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(base+'/status',timeout=10) as response:
        status=json.load(response)
    expected=hashlib.sha256(str(Path(config['_repo_root']).resolve()).casefold().encode()).hexdigest()
    if status.get('service')!='local-inference-provider' or status.get('repo_id')!=expected:
        raise RuntimeError('Listener does not belong to this checkout; no operation sent')
    if operation=='status':return status
    if operation == 'load' and (not isinstance(model, str) or not model):
        raise ValueError('Load requires an exact catalog model id')
    path={'stop':'shutdown','unload':'unload','load':'load'}[operation]
    data = json.dumps({'model':model} if operation == 'load' else {}).encode()
    request=urllib.request.Request(base+'/admin/'+path,data=data,headers={'Content-Type':'application/json'},method='POST')
    timeout = float(config.get('startup_timeout_seconds',120)) + 20 if operation == 'load' else 20
    with opener.open(request,timeout=timeout) as response:
        result = json.load(response)
    if operation in {'load','unload'}:
        # Verify the actual target after the side effect, not just its HTTP ack.
        with opener.open(base+'/status',timeout=10) as response:
            confirmed = json.load(response)
        if (confirmed.get('service') != 'local-inference-provider' or confirmed.get('repo_id') != expected
                or confirmed.get('controller_pid') != status.get('controller_pid')):
            raise RuntimeError('Listener changed during operation; inspect status')
        if operation == 'unload' and confirmed.get('state') != 'unloaded':
            raise RuntimeError('Unload no longer observed; inspect status')
        if operation == 'load' and confirmed.get('loaded_model') != model:
            raise RuntimeError('Selected model no longer ready; inspect status')
        return confirmed
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parent.parent/'config/provider.json')
    parser.add_argument('--profile',type=Path,help='Explicit profile override, for example profiles/swift-xxs-128k.json')
    parser.add_argument('--model',help='Exact catalog alias for explicit load; never changes defaults')
    parser.add_argument('operation',choices=['serve','status','stop','unload','load','register-omo'])
    args=parser.parse_args()
    if args.operation == 'load' and not args.model:
        parser.error('load requires --model')
    if args.model and args.operation != 'load':
        parser.error('--model is only valid with load')
    config,profile,deployment,state=load_config(args.config,args.profile)
    if args.operation=='register-omo':
        from .omo import make_entry,register
        from .backends import model_id, context_size, engine_kind
        models = config.get('_models') or {model_id(profile): {'profile':profile}}
        receipts = []
        entries = {}
        for identifier, model in models.items():
            selected = model['profile']
            engine = engine_kind(selected)
            entry = make_entry(f"http://127.0.0.1:{config['port']}/v1",identifier,
                               context_size(selected),engine=engine,
                               model_name=selected.get('name') if engine == 'llama.cpp' else None)
            provider = selected.get('omoProvider', 'local-llama' if engine == 'llama.cpp' else 'local-ninfer')
            if provider in entries:
                raise ValueError('Catalog models need distinct OmO provider names')
            entries[provider] = entry
        for provider,entry in entries.items():
            receipts.append(register(Path.home()/'.omo/agent/models.json',entry,provider_name=provider))
        result = {'registrations':receipts}
    elif args.operation!='serve':
        result=control(config,args.operation,args.model)
    else:
        from .controller import Controller
        from .server import create_server
        controller=Controller(config,profile,deployment,state)
        server=None
        try:
            server=create_server(config,profile,controller)
            print(json.dumps({'listener':f"http://127.0.0.1:{config['port']}",'state':'unloaded','idle_seconds':config['idle_seconds']}),flush=True)
            server.serve_forever(poll_interval=.2)
        except KeyboardInterrupt:
            pass
        finally:
            if server is not None:server.server_close()
            controller.close()
        return
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
