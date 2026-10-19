"""Explicit live 300-second idle/reload verification; never runs without --run."""
import argparse
import ctypes
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request
from local_provider.config import load_config
from local_provider.backends import model_id
from local_provider.__main__ import control
from local_provider import verification as v


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true',required=True)
    parser.add_argument('--config',type=Path,default=Path('config/provider.json'))
    args=parser.parse_args()
    if os.name!='nt':raise RuntimeError('This live resource check requires native Windows')
    cfg,profile,root,state=load_config(args.config)
    if cfg['idle_seconds']!=300:raise RuntimeError('Acceptance requires the real 300-second idle setting')
    v.BASE=f"http://127.0.0.1:{cfg['port']}";v.MODEL=model_id(profile)
    output=state/'acceptance'/datetime.now().strftime('lifecycle-%Y%m%d-%H%M%S');output.mkdir(parents=True)
    def status():return control(cfg,'status')
    def free():
        p=subprocess.run(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        values=p.stdout.strip().splitlines()
        if len(values)!=1:raise RuntimeError('Exactly one NVIDIA GPU required')
        return int(values[0])
    if status()['active_requests'] or status()['queued_requests']:raise RuntimeError('Existing work; do not interrupt it')
    control(cfg,'unload')
    time.sleep(2)
    before={'status':status(),'free_vram_mib':free()}
    assert before['status']['pid'] is None
    result=v.stream([{'role':'user','content':'Reply with exactly LIFECYCLE_OK.'}],2048,output/'first.sse')
    assert result['content'].strip()=='LIFECYCLE_OK'
    loaded={'status':status(),'free_vram_mib':free()};pid=loaded['status']['pid'];assert pid
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[ctypes.c_uint32,ctypes.c_int,ctypes.c_uint32];kernel.OpenProcess.restype=ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes=[ctypes.c_void_p,ctypes.c_uint32];kernel.WaitForSingleObject.restype=ctypes.c_uint32
    kernel.CloseHandle.argtypes=[ctypes.c_void_p];kernel.CloseHandle.restype=ctypes.c_int
    handle=kernel.OpenProcess(0x100000,False,pid)
    if not handle:raise ctypes.WinError(ctypes.get_last_error())
    start=time.monotonic();rows=[]
    try:
        while True:
            with urllib.request.urlopen(v.BASE+'/v1/models',timeout=5) as response:json.load(response)
            sample=status();sample['observer_elapsed_seconds']=time.monotonic()-start
            rows.append(sample);(output/'idle-samples.json').write_text(json.dumps(rows,indent=2))
            if sample['state']=='unloaded':break
            if time.monotonic()-start>330:raise RuntimeError('Real five-minute idle eviction failed')
            time.sleep(2)
        elapsed=time.monotonic()-start+loaded['status']['idle_elapsed_seconds']
        if elapsed<299:raise RuntimeError('Model left before the configured idle interval')
        if kernel.WaitForSingleObject(handle,10000)!=0:raise RuntimeError('Owned engine process survived unload')
        time.sleep(2)
        unloaded={'status':status(),'free_vram_mib':free(),'idle_elapsed_seconds':elapsed}
        reclaimed=unloaded['free_vram_mib']-loaded['free_vram_mib']
        if reclaimed<8192:raise RuntimeError('Expected GPU weight/cache release was not observed')
        reload=v.stream([{'role':'user','content':'Reply with exactly LIFECYCLE_OK.'}],2048,output/'reload.sse')
        assert reload['content'].strip()=='LIFECYCLE_OK'
        after={'status':status(),'free_vram_mib':free()};assert after['status']['pid'] and after['status']['pid']!=pid
        receipt={'passed':True,'utc':datetime.now(timezone.utc).isoformat(),'before':before,'loaded':loaded,'unloaded':unloaded,'reloaded':after,'reclaimed_vram_mib':reclaimed,'first':result,'reload':reload,'listing_polling_did_not_retain_model':True}
        (output/'result.json').write_text(json.dumps(receipt,indent=2));print(json.dumps(receipt),flush=True)
    finally:kernel.CloseHandle(handle)


if __name__=='__main__':main()
