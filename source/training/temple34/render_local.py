from pathlib import Path
import json,os,sys,time,concurrent.futures
import numpy as np, mujoco as mj, imageio_ffmpeg as ff
from practice80 import Practice
from functools import lru_cache
dest=Path(os.environ['TEMPLE_DEST'])
ev=dest/'Evaluation'
out=Path('panels');out.mkdir(exist_ok=True)
W,H=464,432
@lru_cache(None)
def practice():return Practice(Path('kit'),'temple')
def film(request):
    t0=time.monotonic()
    name,typ,idx,cap=request
    key=name+'-'+typ
    item=json.loads((ev/(key+'.json')).read_text())['runs'][idx]
    q=np.load('tracks/'+key+'.npz')[item['track']]
    assert len(q)==item['policy_inferences']
    n=min(len(q),cap)
    path=out/(key+'-'+str(idx)+'.mp4')
    p=practice()
    sc=item['condition']
    model=p.runner.scene(p.asset,sc)
    model.vis.global_.offwidth=W
    model.vis.global_.offheight=H
    model.vis.quality.offsamples=2
    model.vis.quality.shadowsize=1024
    model.vis.headlight.ambient[:]=[.38,.38,.38]
    model.vis.headlight.diffuse[:]=[.42,.42,.42]
    model.vis.headlight.specular[:]=[.12,.12,.12]
    model.vis.rgba.haze[:]=[.48,.58,.68,1.]
    model.geom('pilot_floor').matid[0]=model.material('groundplane').id
    model.mat_reflectance[:]=0.
    model.mat_specular[:]=0.
    model.mat_texrepeat[:]=[2.1,2.1]
    for k in range(model.ngeom):
        if model.geom(k).name.startswith('patch_'):model.geom_rgba[k,:]=[.2,.53,.54,1.]
    cam=mj.MjvCamera()
    cam.lookat[:]=[0.,0.,.69];cam.azimuth=176;cam.elevation=-10;cam.distance=2.12
    data=mj.MjData(model)
    trajectory=np.pad(q[:,:2],((16,16),(0,0)),mode='edge')
    center=np.stack([np.convolve(v,np.hanning(33)/16,mode='valid') for v in trajectory.T],1)
    state=[]
    writer=ff.write_frames(str(path),(W,H),fps=40,codec='libx264',pix_fmt_in='rgb24',pix_fmt_out='yuv420p',macro_block_size=1,output_params=['-threads','1','-preset','veryfast','-crf','15','-movflags','+faststart'])
    writer.send(None)
    with mj.Renderer(model,height=H,width=W) as renderer:
        opt=mj.MjvOption()
        opt.geomgroup[3:]=0
        for i,pose in enumerate(q[:n]):
            data.qpos[:]=pose
            mj.mj_forward(model,data)
            cam.lookat[:2]=center[i,:]
            renderer.update_scene(data,camera=cam,scene_option=opt)
            renderer.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION]=0
            if i==0 or i%200==0:
                state.append([i,*map(float,pose[:3])])
            writer.send(renderer.render())
    writer.close()
    print(path,n,round(time.monotonic()-t0,2),flush=True)
if __name__=='__main__':
    names=['selected','latest']
    jobs=[(name,'standard',idx,1360) for idx in [0,4,8] for name in names]
    jobs+=[(name,typ,idx,1360) for name in names for typ,idx in [('extra',0),('extra',4)]]
    jobs+=[(name,typ,ind+start,320) for start in [1,2,3] for name in names for typ,ind in [('standard',8),('extra',4)]]
    if 'quick' in sys.argv:film(('selected','standard',8,50))
    else:
        with concurrent.futures.ProcessPoolExecutor(5) as pool:list(pool.map(film,jobs))
