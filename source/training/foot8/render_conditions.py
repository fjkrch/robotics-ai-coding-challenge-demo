"""Render the exact three contestant simulations without changing their physics."""
from pathlib import Path
import sys,json
import numpy as np, mujoco as m, imageio_ffmpeg as ff
base=Path(sys.argv[1]).resolve()
kit=base/'qa8/R1'
sys.path.insert(0,str(kit))
import runner as r
c=r.read(kit/'interface.json')
refs=r.read(kit/'reference-R1.json')
scene=r.read(kit/'practice.json')['scenarios']
modelpath=base/'snapshots/450/model.onnx'
fn=r.preflight(modelpath,c)
asset=kit/'assets/unitree/g1_23dof.xml'
scored=r.read(base/'qa8/R1-results/score.json')
assert r.sha(modelpath)==scored['lineage']['policy_sha256']
panels=[]
verified=[]
for i,sc in enumerate(scene):
    frames=[]
    orig=m.mj_step
    count=[0]
    def step(model,data):
        orig(model,data)
        count[0]+=1
        if count[0]%10==0:
            frames.append(data.qpos.copy())
    try:
        m.mj_step=step
        row=r.rollout(asset,c,refs,sc,fn,False)[0]
    finally:
        m.mj_step=orig
    assert row['stop_reason']=='clip_complete' and len(frames)==896
    assert row=={a:b for a,b in scored['environments'][i]['starts'][0].items() if a!='start_tick'}
    verified.append(dict(label=sc['label'],frames=len(frames),score=row['technical'],parity=True))
    model=r.scene(asset,sc)
    model.vis.global_.offwidth=512
    model.vis.global_.offheight=608
    model.vis.quality.offsamples=2
    model.vis.headlight.ambient[:]=[.36,.36,.36]
    model.vis.headlight.diffuse[:]=[.40,.40,.40]
    model.vis.headlight.specular[:]=[.1,.1,.1]
    model.vis.rgba.haze[:]=[.65,.77,.86,1.]
    model.geom('pilot_floor').matid[0]=model.material('groundplane').id
    model.mat_reflectance[:]=0.
    model.mat_specular[:]=0.
    model.mat_texrepeat[:]=[3.,3.]
    for j in range(model.ngeom):
        if model.geom(j).name.startswith('patch_'):
            model.geom_rgba[j,:]=[.13,.49,.48,1.]
    panels.append((model,m.MjData(model),np.asarray(frames)))
print(verified,flush=True)
r.write(base/'snapshots/450/frame-checks.json',verified)
cam=m.MjvCamera()
cam.lookat[:]=[0.,0.,.66];cam.azimuth=165;cam.elevation=-14;cam.distance=2.16
writer=ff.write_frames(str(base/'snapshots/450/conditions.mp4'),(1536,608),fps=40,codec='libx264',quality=8,output_params=['-threads','2','-preset','veryfast','-movflags','+faststart'])
writer.send(None)
# Use a separate rendering context for each terrain.
for j,(model,data,q) in enumerate(panels):
    dest=base/f'panel{j}.mp4'
    stream=ff.write_frames(str(dest),(512,608),fps=40,codec='libx264',quality=8,output_params=['-threads','2','-preset','veryfast'])
    stream.send(None)
    with m.Renderer(model,height=608,width=512) as renderer:
        for i,x in enumerate(q):
            data.qpos[:]=x
            m.mj_forward(model,data)
            renderer.update_scene(data,camera=cam)
            stream.send(renderer.render().tobytes())
    stream.close()
    print('finished',j,flush=True)
sources=[ff.read_frames(str(base/f'panel{j}.mp4'),input_params=['-threads','1']) for j in range(3)]
for src in sources:next(src)
for i in range(896):
    writer.send(np.hstack([np.frombuffer(next(src),dtype=np.uint8).reshape(608,512,3) for src in sources]).tobytes())
for src in sources:src.close()
writer.close()
print('rendered all 896 frames',flush=True)
