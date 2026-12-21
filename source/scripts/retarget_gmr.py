"""Retarget an authored, non-dataset human BVH with the pinned GMR IK solver."""
import argparse,hashlib,json,math,pathlib,shutil,subprocess,sys,tempfile
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
H='74c725cdb3b4ca19af00eec500fdcd520f0bcd53'
HERE=pathlib.Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf8')
def bvh(dest):
    # Authored offsets in centimeters, Y up and Z forward; angles are in degrees.
    def joint(n,xyz,*children):return (n,xyz,children)
    def leg(side,sgn):
        return joint(side+'UpLeg',(9*sgn,-2,0),joint(side+'Leg',(0,-43,0),joint(side+'Foot',(0,-43,0),joint(side+'Toe',(0,-3,12)))))
    def arm(side,sgn):
        return joint(side+'Arm',(18*sgn,3,0),joint(side+'ForeArm',(27*sgn,0,0),joint(side+'Hand',(24*sgn,0,0))))
    tree=joint('Hips',(0,0,0),joint('Spine',(0,10,0),joint('Spine2',(0,22,0),arm('Left',1),arm('Right',-1),joint('Head',(0,27,0)))),leg('Left',1),leg('Right',-1))
    order=[]; lines=['HIERARCHY']
    def rec(x,depth):
        name,xyz,kids=x;order.append(name); d='  '*depth
        lines.extend([d+('ROOT ' if depth==0 else 'JOINT ')+name,d+'{',d+'  OFFSET '+' '.join(map(str,xyz)),
          d+'  CHANNELS '+('6 Xposition Yposition Zposition ' if depth==0 else '3 ')+'Zrotation Xrotation Yrotation'])
        if kids:
            for i in kids:rec(i,depth+1)
        else:lines.extend([d+'  End Site',d+'  {',d+'    OFFSET 0 2 0',d+'  }'])
        lines.append(d+'}')
    rec(tree,0);n=25
    lines.extend(['MOTION',f'Frames: {n}','Frame Time: 0.033333333333'])
    for t in range(n):
        wave=math.sin(2*math.pi*t/(n-1)); values=[0,91,0]
        z={'LeftArm':-57+8*wave,'RightArm':57-8*wave,'LeftForeArm':-11,'RightForeArm':11,'Spine2':2*wave}
        for name in order:values.extend([z.get(name,0),0,0])
        lines.append(' '.join(f'{v:.6f}' for v in values))
    dest.write_text('\n'.join(lines)+'\n')
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--gmr',required=True,type=pathlib.Path);parser.add_argument('--out',required=True,type=pathlib.Path)
    parser.add_argument('--release',default=HERE,type=pathlib.Path)
    a=parser.parse_args(); source=a.gmr.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    assert subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()==H
    asset=a.release/'assets/unitree/g1_23dof.xml'; c=json.loads((a.release/'kit/interface.json').read_bytes())
    data=out/'synthetic-arms.bvh';bvh(data)
    native=mj.MjModel.from_xml_path(str(asset))
    actual_names={mj.mj_id2name(native,mj.mjtObj.mjOBJ_BODY,i) for i in range(native.nbody)}
    cfg0=source/'general_motion_retargeting/ik_configs/bvh_lafan1_to_g1.json'
    cfg=json.loads(cfg0.read_bytes())
    aliases={}
    for k in ['ik_match_table1','ik_match_table2']:
        mapping=cfg[k]
        for name in list(mapping):
            if name in actual_names:continue
            side=name.split('_')[0]
            target=side+'_wrist_roll_rubber_hand' if side in {'left','right'} and ('wrist' in name or 'rubber_hand' in name) else None
            if target not in actual_names or target in mapping:raise RuntimeError('Unmapped upstream IK task '+name)
            mapping[target]=mapping.pop(name);aliases[name]=target
    cfg1=out/'pilot-23dof-ik.json';write(cfg1,cfg)
    orig=source/'general_motion_retargeting/motion_retarget.py'
    with tempfile.TemporaryDirectory() as t:
        base=pathlib.Path(t);dst=base/'general_motion_retargeting'
        shutil.copytree(source/'general_motion_retargeting',dst)
        code=orig.read_text(encoding='utf8')
        locate='''                    raise RuntimeError(
                        f"Robot body not found: {body_name}"
                    )'''
        assert code.count(locate)==1
        # Change collision-group collection only. Drop nonexistent 29-actuator bodies, retain equivalent hand on 23.
        code=code.replace(locate,'''                    side = body_name.split("_")[0]
                    if body_name in ("left_rubber_hand", "right_rubber_hand"):
                        body_id = mj.mj_name2id(self.model, mj.mjtObj.mjOBJ_BODY, side + "_wrist_roll_rubber_hand")
                    if body_id < 0 and body_name in (
                        "waist_roll_link", "waist_yaw_link", "left_wrist_roll_link", "right_wrist_roll_link",
                        "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_yaw_link", "right_wrist_yaw_link"
                    ):
                        continue
                    if body_id < 0:
                        raise RuntimeError(f"Robot body not found: {body_name}")''')
        patched=dst/'motion_retarget.py';patched.write_text(code,encoding='utf8')
        adapted_sha=sha(patched)
        sys.path.insert(0,t)
        (dst/'__init__.py').write_text('')
        from general_motion_retargeting.motion_retarget import GeneralMotionRetargeting as GMR
        from general_motion_retargeting.params import ROBOT_XML_DICT,IK_CONFIG_DICT
        from general_motion_retargeting.utils.lafan1 import load_bvh_file
        ROBOT_XML_DICT['pilot23']=asset
        IK_CONFIG_DICT['bvh_lafan1']['pilot23']=cfg1
        frames,height=load_bvh_file(str(data),format='lafan1')
        gmr=GMR('bvh_lafan1','pilot23',actual_human_height=height,solver='proxqp',verbose=False)
        src=np.asarray([gmr.retarget(row,align_robot_to_ground=True,ground_clearance=.002) for row in frames])
    assert src.shape==(25,30) and np.isfinite(src).all()
    jt=[mj.mj_name2id(native,mj.mjtObj.mjOBJ_JOINT,k) for k in c['joint_order']]
    assert min(jt)>0 and len(set(jt))==23 and native.actuator_trnid[:,0].tolist()==jt
    q=src[:,native.jnt_qposadr[jt]]
    ts=np.arange(len(src))/30; target=np.arange(round(ts[-1]*40)+1)/40
    rr=np.stack([np.interp(target,ts,q[:,j]) for j in range(q.shape[1])],axis=-1)
    xyz=np.stack([np.interp(target,ts,src[:,j]) for j in range(3)],axis=-1)
    orient=Slerp(ts,Rotation.from_quat(src[:,3:7],scalar_first=True))(target).as_quat(scalar_first=True)
    limits=np.asarray(c['output']['joint_limits'])
    excess=float(max((limits[:,0]-rr).max(),(rr-limits[:,1]).max(),0.))
    assert excess<1e-3,excess
    # Source foot positions are fixed by construction. These are reference labels, not observed contacts.
    stands=[[True,True] for _ in target]
    doc={'label':'GMR retarget of authored pilot-only BVH, not event motion','round':'R1','fps':40,'units':'rad','resampling':'linear unwrapped joint angles/base XYZ; quaternion SLERP','joint_order':c['joint_order'],'joints':rr.tolist(),'stance':stands,'base_xyz_m':xyz.tolist(),'base_orientation_wxyz':orient.tolist()}
    result=out/'GMR-pilot-reference.json';write(result,doc)
    proof={'gmr_commit':H,'model_sha256':sha(asset),'upstream_ik_sha256':sha(cfg0),'adapted_ik_sha256':sha(cfg1),'upstream_solver_source_sha256':sha(orig),'adapted_solver_sha256':adapted_sha,'explicit_hand_task_aliases':aliases,'input_sha256':sha(data),'output_sha256':sha(result),
         'source_rate_hz':30,'target_rate_hz':40,'source_frames':len(src),'target_frames':len(target),'resampling':doc['resampling'],'source_units':'cm/deg BVH transformed by upstream loader to meters and quaternions','target_units':'base meters, joint rad, WXYZ orientation','stance':'authored both-feet stance; not robot-contact measurement','named_actuator_map_passed':True,'bound_tolerance_rad':1e-3,'max_limit_excess_rad':excess}
    write(out/'GMR-evidence.json',proof)
    print(json.dumps(proof))
if __name__=='__main__':main()
