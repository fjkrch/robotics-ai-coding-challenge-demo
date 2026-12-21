import fast_simplification as fs,numpy as np
from pathlib import Path
import struct
base=Path('kit/assets/unitree')
target=Path('renderonly')
(target/'meshes').mkdir(exist_ok=True,parents=True)
xml=(base/'g1_23dof.xml').read_text()
(target/'g1_23dof.xml').write_text(xml)
dt=np.dtype([('normal','<f4',3),('verts','<f4',(3,3)),('data','<u2')])
for f in (base/'meshes').glob('*'):
 if f.suffix.lower()!='.stl':continue
 z=np.fromfile(f,dtype=dt,offset=84)
 assert len(z)==int.from_bytes(f.read_bytes()[80:84],'little')
 verts,faces=np.unique(z['verts'].reshape(-1,3),axis=0,return_inverse=True)
 pts,inds=fs.simplify(verts.astype('d'),faces.reshape(-1,3).astype('i'),target_count=min(len(z),max(520,int(len(z)**.5*8))))
 tri=pts[inds];normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
 res=np.zeros(len(tri),dtype=dt)
 res['normal']=normals/np.maximum(np.linalg.norm(normals,axis=1)[:,None],1e-12)
 res['verts']=tri
 (target/'meshes'/f.name).write_bytes(b'\0'*80+struct.pack('<I',len(tri))+res.tobytes())
