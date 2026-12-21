"""Screen poses from a single verified clip for practice-only reference initialization."""
import numpy as np
import mujoco as mj

def screen(k):
    sc=dict(terrain_seed=8124,roughness=0.,friction=.9)
    m=k.runner.scene(k.asset,sc)
    d=mj.MjData(m)
    feet=[m.body(f"{side}_ankle_roll_link").id for side in ("left","right")]
    footgeom=np.flatnonzero(np.isin(m.geom_bodyid,feet)&(m.geom_type==mj.mjtGeom.mjGEOM_SPHERE)&(m.geom_contype>0))
    assert len(footgeom)==8
    torso=m.body('torso_link').id
    vel=np.zeros((len(k.motion),m.nv))
    for i in range(len(vel)):
        a,b=max(0,i-1),min(len(vel)-1,i+1)
        mj.mj_differentiatePos(m,vel[i],(b-a)/k.hz,k.motion[a],k.motion[b])
    ranked=[]
    for i,q in enumerate(k.motion):
        d.qpos[:]=q
        d.qvel[:]=vel[i]
        mj.mj_forward(m,d)
        up=d.xmat[torso,8]
        if up<.80 or q[2]<.55 or abs(vel[i,6:]).max()>5.0:continue
        if any(min(m.geom_bodyid[c.geom1],m.geom_bodyid[c.geom2])>0 and c.dist<-.001 for c in d.contact):continue
        xyz=d.geom_xpos[footgeom].copy()
        z=xyz[:,2]-m.geom_size[footgeom,0]
        if abs(z.min())>.012: continue
        use=z<z.min()+.012
        xy=xyz[use,:2]
        com=d.subtree_com[1,:2]
        # Distance to support bounds is a screening heuristic, not a balance guarantee.
        margin=np.linalg.norm(com-np.clip(com,xy.min(0),xy.max(0)))
        if margin>.165:continue
        both=len(np.unique(m.geom_bodyid[footgeom[use]]))==2
        rank=margin+.05*(1.-up)+.008*np.linalg.norm(vel[i,6:])+.045*(not both)
        pos=q.copy()
        pos[:2]=0.
        pos[2]+=.0015-z.min()
        ranked.append((rank,i,pos,vel[i],margin,both))
    ranked.sort(key=lambda row:row[0])
    if len(ranked)<20: raise RuntimeError("Too few valid initial states")
    idx=np.array([r[1] for r in ranked])
    pos=np.stack([r[2] for r in ranked])
    v=np.stack([r[3] for r in ranked])
    meta={"eligible":len(idx),"possible":len(k.motion),"both_feet":sum(int(r[5]) for r in ranked),
          "max_support_box_distance_m":round(float(max(r[4] for r in ranked)),5),
          "time_bins":len(set(idx//k.hz)),"first_12_easiest_ticks":idx[:12].tolist()}
    return idx,pos,v,meta
if __name__=="__main__":
    import sys
    from clip_practice import Practice
    for name in ("street","temple"):
        k=Practice(sys.argv[1],name)
        print(name,screen(k)[-1])
