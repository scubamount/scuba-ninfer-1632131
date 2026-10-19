"""Explicit GPU-only capacity qualification. Runs inference only with --run."""
import argparse
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import urllib.request


def find_frontier(trial, baseline, ceiling, resolution):
    if not trial(baseline):
        raise RuntimeError('Verified baseline no longer fits current desktop conditions')
    low, high = baseline // resolution, ceiling // resolution
    while low < high:
        middle = (low + high + 1) // 2
        if trial(middle * resolution): low = middle
        else: high = middle - 1
    return low * resolution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--deployment-root', type=Path, required=True)
    parser.add_argument('--memory-log', type=Path, required=True)
    parser.add_argument('--profile', type=Path, default=Path('profiles/swift-xxs-128k.json'))
    parser.add_argument('--port', type=int, default=18082)
    parser.add_argument('--resolution', type=int, default=1024)
    args = parser.parse_args()
    from local_provider import verification as v
    root = args.deployment_root.resolve()
    original = json.loads(args.profile.read_text())
    if original['parameters']['--kv-dtype'] != 'rk4v4-e8':
        raise RuntimeError('This qualification preserves the approved KV precision')
    if original['parameters']['--cuda-memory-policy'] != 'strict-512-64':
        raise RuntimeError('Strict residency and 512MiB reserve must remain enabled')
    base = f'http://127.0.0.1:{args.port}'
    try:
        with socket.create_connection(('127.0.0.1',args.port),timeout=1):
            raise RuntimeError('Backend port occupied; no process adopted or stopped')
    except (ConnectionRefusedError, TimeoutError): pass
    output = Path('state/capacity') / datetime.now().strftime('%Y%m%d-%H%M%S')
    output.mkdir(parents=True,exist_ok=False)
    trials=[]

    def gpu_free():
        result = subprocess.run(['nvidia-smi','--query-gpu=memory.free',
                                 '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        values=result.stdout.strip().splitlines()
        if len(values)!=1: raise RuntimeError('This qualification requires exactly one NVIDIA GPU')
        return int(values[0])

    def launch(n):
        profile=copy.deepcopy(original)
        p=profile['parameters'];p['--max-context']=str(n);p['--kv-capacity']=str(n)
        p['--host']='127.0.0.1';p['--port']=str(args.port);p['--max-concurrency']='1'
        command=[str(root/profile['enginePath']),str(root/profile['modelPath'])]
        for key,value in p.items():
            command.append(key)
            if value is not None:command.append(str(value))
        env=os.environ.copy()
        for key,value in profile['environment'].items():
            if value is None:env.pop(key,None)
            else:env[key]=str(value)
        log=(output/f'{n}-{time.time_ns()}.log').open('x',encoding='utf-8')
        child=subprocess.Popen(command,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT)
        return child,log,profile

    def stop(child,log):
        if child.poll() is None:
            child.terminate()
            try:child.wait(timeout=20)
            except subprocess.TimeoutExpired:child.kill();child.wait(timeout=20)
        log.close()

    def ready(child,n):
        deadline=time.monotonic()+120
        while time.monotonic()<deadline:
            if child.poll() is not None:raise RuntimeError('engine startup rejected')
            try:
                with urllib.request.urlopen(base+'/stats',timeout=2) as response:data=json.load(response)
                c=data['capacity']
                if c['max_context']!=n or c['kv_capacity_tokens']!=n:
                    raise RuntimeError('logical/physical context mismatch')
                if not data['memory']['cuda_residency']['verified']:
                    raise RuntimeError('dedicated residency unverified')
                return data
            except (urllib.error.URLError,TimeoutError):time.sleep(0.2)
        raise RuntimeError('startup readiness timeout')

    def trial(n):
        child=log=None;record={'context':n,'kind':'startup-fit','utc':datetime.now(timezone.utc).isoformat()}
        try:
            child,log,_=launch(n);record['pid']=child.pid;record['log']=str(Path(log.name).relative_to(output))
            data=ready(child,n)
            free=[]
            for _ in range(8):free.append(gpu_free());time.sleep(0.15)
            record['min_free_vram_mib']=min(free)
            record['residency']=data['memory']['cuda_residency']
            record['passed']=min(free)>=512
        except Exception as error:
            record['passed']=False;record['error']=str(error)
        finally:
            if child is not None:stop(child,log)
            trials.append(record)
            (output/'startup-trials.json').write_text(json.dumps(trials,indent=2),encoding='utf-8')
            print(json.dumps(record),flush=True)
        return record['passed']

    maximum=find_frontier(trial,131072,262144,args.resolution)
    # Startup is not qualification. Populate context at the frontier, and lower
    # it explicitly by one search step if the real workload violates a guard.
    while maximum>=131072:
        child,log,profile=launch(maximum)
        try:
            ready(child,maximum)
            v.BASE=base;v.MODEL=profile['parameters']['--model-id']
            messages,measured,expected=v.long_prompt(maximum-8192)
            folder=output/f'populated-{maximum}';folder.mkdir(exist_ok=False)
            (folder/'input.json').write_text(json.dumps({'messages':messages,'counted':measured}),encoding='utf-8')
            start=datetime.now(timezone.utc)
            result=v.stream(messages,8192,folder/'long.sse')
            end=datetime.now(timezone.utc)
            if json.loads(result['content'])!=expected:raise RuntimeError('distributed retrieval failed')
            actual=result['usage']['prompt_tokens']
            if actual>maximum-8192 or abs(actual-measured)>128:raise RuntimeError('input/reserve validation failed')
            deadline=time.monotonic()+15
            while True:
                samples=[]
                lines=args.memory_log.read_text(encoding='utf-8-sig').splitlines()
                for i,line in enumerate(lines):
                    try:samples.append(json.loads(line))
                    except json.JSONDecodeError:
                        if i!=len(lines)-1:raise
                if samples and datetime.fromisoformat(samples[-1]['utc'])>=end:break
                if time.monotonic()>deadline:raise RuntimeError('sampler missing request end')
                time.sleep(.5)
            limits={'context':maximum,'host_ram_limit_gib':16,'min_free_vram_mib':512}
            result['memory_gate']=v.evaluate_memory(samples,start,end,limits)
            result.update({'context':maximum,'counted_input':measured,'output_reserve':8192,'three_position_recall_pass':True,'search_resolution':args.resolution})
            (folder/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            (folder/'memory-samples.json').write_text(json.dumps(samples,indent=2),encoding='utf-8')
            profile['id']='swift-xxs-max';profile['name']=f'Swift XXS {maximum} total (qualified desktop snapshot)'
            profile['parameters']['--port']='18081'
            profile['notes']={'qualified_context':maximum,'resolution':args.resolution,
                              'kv':'rk4v4-e8; rotated E8 INT4 keys and packed INT4 values, not TurboQuant',
                              'scope':'One stream; output reserve8192; normal applications open; no RAM spill'}
            (Path('profiles')/'swift-xxs-max.json').write_text(json.dumps(profile,indent=2),encoding='utf-8')
            (output/'qualification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
            print('QUALIFIED '+json.dumps(result),flush=True)
            return
        except Exception as error:
            print('POPULATED_REJECTED '+json.dumps({'context':maximum,'error':str(error)}),flush=True)
            (output/f'rejected-{maximum}.json').write_text(json.dumps({'context':maximum,'error':str(error)}),encoding='utf-8')
            maximum-=args.resolution
        finally:stop(child,log)
    raise RuntimeError('No populated profile passed; original128K evidence remains historical, not a current pass')

if __name__=='__main__':main()
