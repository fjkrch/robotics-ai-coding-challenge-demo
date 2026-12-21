"""Fetch only allowlisted upstream assets. --verify enforces the committed lock."""
import argparse, concurrent.futures, hashlib, json, pathlib, re, urllib.request
from xml.etree import ElementTree as ET
ROOT=pathlib.Path(__file__).resolve().parents[1]
U='382cc78ce359d789ed26c7ecdc29b638d9fcd776'
G='74c725cdb3b4ca19af00eec500fdcd520f0bcd53'
S='6733128a3d8a523b1418b06bca3cdf61c8b0987f'
SONIC={'model_decoder.onnx':'c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed','model_encoder.onnx':'013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3','observation_config.yaml':None,'LICENSE':None}
def sha(p): return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
def fetch(url,p,digest=None):
    if p.exists() and (not digest or sha(p)==digest): return
    p.parent.mkdir(parents=True,exist_ok=True)
    import shutil,time
    t=p.with_suffix(p.suffix+'.part')
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Humanoid-Dance-Pilot/1'}),timeout=90) as q, t.open('wb') as out: shutil.copyfileobj(q,out)
            if digest and sha(t)!=digest: raise ValueError('Pinned checksum mismatch: '+p.name)
            t.replace(p);return
        except (OSError, ValueError):
            if i==2: raise
            time.sleep(1+i)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sonic',action='store_true'); ap.add_argument('--verify',action='store_true')
    a=ap.parse_args(); lock=ROOT/'asset-lock.json'
    prior=json.loads(lock.read_text()) if lock.exists() else {}
    unit=ROOT/'assets'/'unitree'
    u=f'https://raw.githubusercontent.com/unitreerobotics/unitree_ros/{U}/'
    base=u+'robots/g1_description/'
    model=unit/'g1_23dof.xml'
    def unitget(item):
        rel,url=item
        p=unit/rel
        expected=prior.get('unitree',{}).get('assets',{}).get(rel,{}).get('sha256')
        if a.verify and not expected: raise ValueError('Missing asset lock: '+rel)
        fetch(url,p,expected)
        return rel,{'url':url,'sha256':sha(p),'bytes':p.stat().st_size}
    record=dict([unitget((model.name,base+model.name))])
    files=sorted({n.attrib['file'] for n in ET.parse(model).findall('.//mesh') if 'file' in n.attrib})
    assert all(re.fullmatch(r'[\w.-]+',x) for x in files)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        record.update(pool.map(unitget, [('LICENSE',u+'LICENSE'),('UPSTREAM_README.md',base+'README.md')]+[(f'meshes/{f}',base+'meshes/'+f) for f in files]))
    source={'unitree':{'revision':U,'variant':model.name,'license':'BSD-3-Clause (repository license, retain notice)','assets':record},
    'gmr':{'source':'https://github.com/YanjieZe/GMR','revision':G,'license':'MIT (code; external motions have separate terms)'},
    'sonic':{'source':'https://huggingface.co/nvidia/GEAR-SONIC','revision':S,'implementation_source':'https://github.com/NVlabs/GR00T-WholeBodyControl','implementation_revision':'1e1ec4f5f27e6c3e03048f693bd7c60cce04afda','license':'NVIDIA terms in upstream LICENSE; never included in kit','variant':'original 29-DoF','files':prior.get('sonic',{}).get('files',{})},
    'mujoco':{'version':'4.0.1','source':'https://github.com/google-deepmind/mujoco/releases/tag/4.0.1'}}
    if a.sonic:
        for f,expected in SONIC.items():
            url=f'https://huggingface.co/nvidia/GEAR-SONIC/resolve/{S}/{f}'
            p=ROOT/'research'/'sonic'/f
            pinned=prior.get('sonic',{}).get('files',{}).get(f,{}).get('sha256') or expected
            fetch(url,p,pinned)
            source['sonic']['files'][f]={'url':url,'sha256':sha(p),'bytes':p.stat().st_size}
    if not a.verify or (a.sonic and source!=prior): lock.write_text(json.dumps(source,indent=2,sort_keys=True)+'\n',encoding='utf8')
    print(json.dumps({'unitree_model':record[model.name],'mesh_count':len(files),'sonic_assets_fetched':a.sonic}))
if __name__=='__main__': main()
