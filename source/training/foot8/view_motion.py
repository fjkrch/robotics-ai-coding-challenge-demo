"""Fixed world camera. All three panels start at a common heading and position."""
import sys
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np,mujoco as m,imageio_ffmpeg as ff
kit=Path.home()/'humanoid-dance-bootstrap/kit'
sys.path.insert(0,str(kit))
import runner as k
from practice80 import Practice
root=Path(sys.argv[1]);dpath=Path(sys.argv[2])
pr=Practice(kit,'street')
c=pr.c
sc=k.read(kit/'practice.json')['scenarios'][0]
def poses(path):
    fn=k.preflight(path,c)
    model=k.scene(pr.asset,sc)
    data=m.MjData(model)
    data.qpos[:]=np.r_[c['reset']['base_xyz_m'],c['reset']['base_quaternion_wxyz'],pr.base]
    qi=model.jnt_qposadr[model.actuator_trnid[:,0]]
    vi=model.jnt_dofadr[model.actuator_trnid[:,0]]
    last=np.zeros(23);rng=np.random.default_rng(20)
    m.mj_forward(model,data)
    rows=[]
    for i in range(pr.end):
        last=fn(k.observation(data,qi,vi,rng,0.,last,i))
        target=k.targets(c,last)
        for j in range(pr.repeat):
            data.ctrl[:]=pr.kp*(target-data.qpos[qi])-pr.kd*data.qvel[vi]
            m.mj_step(model,data)
        if data.qpos[2]<.42:raise RuntimeError('fell during render')
        if i>=pr.begin:rows.append(data.qpos.copy())
    return np.array(rows)
tgt=pr.motion.copy()
w,x,y,z=tgt[0,3:7]
angle=-np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
ca,sa=np.cos(angle),np.sin(angle)
tgt[:,:2]=(tgt[:,:2]-tgt[0,:2])@np.array([[ca,sa],[-sa,ca]])
for q in tgt:
    m.mju_mulQuat(q[3:7],np.array([np.cos(angle/2),0.,0.,np.sin(angle/2)]),q[3:7].copy())
panels=np.stack([tgt,poses(root/'parent.onnx'),poses(dpath/'model.onnx')])
np.savez_compressed(dpath/'poses.npz',q=panels)
xml=ET.parse(pr.asset).getroot()
compiler=xml.find('compiler')
compiler.set('meshdir',str((pr.asset.parent/compiler.get('meshdir','meshes')).resolve()))
world=xml.find('worldbody');assets=xml.find('asset')
assets.extend(ET.fromstring('''<add><texture name="matgrid" type="2d" builtin="checker" width="256" height="256" rgb1=".50 .61 .68" rgb2=".57 .66 .73"/>
<material name="tiles" texture="matgrid" texrepeat="3 3" texuniform="true" reflectance="0" specular="0"/></add>'''))
for body in xml.findall('worldbody'):
    for g in body.findall('geom'):
        if g.get('type')=='plane':body.remove(g)
    for light in body.findall('light'):body.remove(light)
for sky in xml.findall(".//texture[@type='skybox']"):
    sky.set('rgb1','.29 .41 .50')
    sky.set('rgb2','.56 .68 .78')
for lamp in xml.findall('.//headlight'):
    lamp.set('ambient','.32 .32 .32')
    lamp.set('specular','.18 .18 .18')
    lamp.set('diffuse','.42 .42 .42')
world.extend(ET.fromstring('''<add><geom type="plane" size="10 10 .1" material="tiles"/>
<light pos="1 -1 2.5" dir="-.4 .4 -1" diffuse=".49 .49 .49"/>
<light pos="-1 1 2" dir=".4 -.4 -1" diffuse=".24 .24 .24" castshadow="false"/></add>'''))
model=m.MjModel.from_xml_string(ET.tostring(xml,encoding='unicode'))
model.vis.global_.offwidth=512;model.vis.global_.offheight=608
model.vis.quality.offsamples=2
model.vis.rgba.haze[:]=[.68,.8,.87,1]
camera=m.MjvCamera()
camera.lookat[:]=[0.,0.,.66];camera.azimuth=165;camera.elevation=-14;camera.distance=2.08
data=m.MjData(model)
dest=dpath/'fixed2.mp4'
writer=ff.write_frames(str(dest),(1536,608),fps=40,codec='libx264',quality=8,output_params=['-threads','2','-preset','veryfast','-movflags','+faststart'])
writer.send(None)
with m.Renderer(model,height=608,width=512) as renderer:
    for i in range(panels.shape[1]):
        frames=[]
        for q in panels[:,i]:
            data.qpos[:]=q
            m.mj_forward(model,data)
            renderer.update_scene(data,camera=camera)
            frames.append(renderer.render().copy())
        writer.send(np.hstack(frames).tobytes())
        if i%120==0:print('render',i,flush=True)
writer.close()
print(dest,flush=True)
