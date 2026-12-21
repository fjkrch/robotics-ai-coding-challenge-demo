"""Foot-placement curriculum, with a hard deadline and reserved final testing time."""
import argparse,json,signal
from pathlib import Path
from datetime import datetime,timezone,timedelta
from engine6 import *
from clip_starts import screen
from practice80 import Practice,sha,assess,scenarios,test
from onnx import load,numpy_helper

STOP=False
def stop(*args):
    global STOP
    STOP=True

STAGES=[
    dict(name="stand",start=0,share=0.,pool=0.,window=120,noise=.005,gain=.035,push=.045),
    dict(name="supported",start=400,share=.25,pool=.25,window=80,noise=.008,gain=.05,push=.08),
    dict(name="varied",start=1200,share=.375,pool=.65,window=160,noise=.010,gain=.08,push=.12),
    dict(name="full",start=2600,share=.50,pool=1.,window=1600,noise=.019,gain=.14,push=.22)]
class DanceArena(Arena):
    def __init__(self,k,worlds,group,seed):
        self.ready=False
        super().__init__(k,worlds,group,seed)
        self.ready=True
        self.last=torch.zeros((worlds,23),device=DEVICE)
        self.default=torch.tensor(k.c['default_joint_pos'],device=DEVICE)
        self.scales=torch.tensor(k.c['output']['scale'],device=DEVICE)
        self.lo,self.hi=torch.tensor(k.c['output']['joint_limits'],device=DEVICE).T
        self.limit=torch.full_like(self.age,k.length)
        self.from_clip=torch.zeros(worlds,device=DEVICE,dtype=torch.bool)
        self.bin_id=torch.zeros(worlds,device=DEVICE,dtype=torch.long)
        bins=math.ceil(len(k.motion)/k.hz)
        self.failed_bins=torch.zeros(bins,device=DEVICE)
        self.tries_bins=torch.zeros_like(self.failed_bins)
        self.starts=torch.zeros(len(k.motion)+1,dtype=torch.long,device=DEVICE)
        self.rank=torch.arange(worlds,device=DEVICE)
        self.floor_raise=(0.,.006,.010,.016)[group]
        self.advance(STAGES[0])
        self.mask.fill_(True)
        self.reset(self.mask)

    def advance(self,stage):
        self.stage=dict(stage,horizon=self.kit.length)
        self.reweight()

    def reweight(self):
        k=self.kit
        limit=max(1,int(len(k.ticks)*self.stage["pool"]))
        self.allowed=limit
        idx=k.ticks[:limit]//k.hz
        # Bin weighting is uniform plus a small correction for challenging sections.
        rate=(self.failed_bins+1.)/(self.tries_bins+2.)
        counts=torch.zeros_like(rate).scatter_add_(0,idx,torch.ones_like(idx,dtype=torch.float32))
        weights=(.70+.30*rate[idx]/rate[counts>0].mean().clamp_min(.001))/counts[idx]
        # Oversample the raised-foot window without losing coverage of other poses.
        weights=weights*(1.+1.50*(~k.stance[k.ticks[:limit]+k.begin]).any(1).float())
        self.cdf=weights.cumsum(0)/weights.sum()

    def reset(self,mask):
        if not self.ready:
            return super().reset(mask)
        k=self.kit
        super().reset(mask)
        n=self.worlds
        self.last.masked_fill_(mask[:,None],0.)
        sub=self.rank < int(self.stage["share"]*n)
        pick=torch.searchsorted(self.cdf,torch.rand(n,device=DEVICE)).clamp_max(self.allowed-1)
        # Train on both the three public starts and other screened poses.
        # Mix fresh random samples, reference lift starts and the exact evaluator starts.
        elevated=k.lift_rows[torch.randint(len(k.lift_rows),(n,),device=DEVICE)]
        pick=torch.where(torch.rand(n,device=DEVICE)<k.lift_fraction,elevated,pick)
        pick=torch.where(self.rank%4==0,k.forced[self.rank%3],pick)
        tick=k.ticks[pick]
        self.from_clip.copy_(torch.where(mask,sub,self.from_clip))
        self.offset.copy_(torch.where(mask,torch.where(sub,tick+k.begin,0),self.offset))
        standing_limit=k.stand if self.stage["name"]=="stand" else k.length
        self.limit.copy_(torch.where(mask,torch.where(sub,self.stage["window"],standing_limit),self.limit))
        self.bin_id.copy_(torch.where(mask,tick//k.hz,self.bin_id))
        self.starts.scatter_add_(0,torch.where(sub,tick+1,0),mask.long())
        sampled=k.poses[pick].clone()
        sampled[:,2]+=self.floor_raise
        randomized=mask&sub
        self.q.copy_(torch.where(randomized[:,None],sampled,self.q))
        self.v.copy_(torch.where(randomized[:,None],k.velocities[pick],self.v))
        self.previous.copy_(torch.where(randomized[:,None],sampled[:,self.qi],self.previous))
        if self.group and self.kit.level==2:
            noise=self.stage["noise"]*torch.rand((n,1),device=DEVICE)
            gain=1+self.stage["gain"]*(2*torch.rand(n,device=DEVICE)-1)
            self.noise.copy_(torch.where(mask[:,None],noise,self.noise))
            self.gain.copy_(torch.where(mask,gain,self.gain))
            self.domain[:,1]=self.noise[:,0]
            self.domain[:,3]=self.gain

    def observe(self):
        p = self.q[:, self.qi] + self.noise*torch.randn((self.worlds,23),device=DEVICE)
        v = self.v[:, self.vi] + 4*self.noise*torch.randn_like(p)
        # The critic receives 16 additional simulator values during training.
        # Newly reset rows use the upright orientation until the first step.
        up = self.up[:,self.torso,2,:]
        up = torch.where((self.age==0)[:,None],torch.tensor([0.,0.,1.],device=DEVICE),up)
        extra = torch.cat([up, self.q[:,2:3]-.79, self.v[:,:6],
                           self.age[:,None]/self.stage["horizon"],self.domain],dim=1)
        if self.dance is not None:
            extra[:,10] = (self.offset+self.age)/len(self.dance)
        w,x,y,z=self.q[:,3:7].unbind(-1)
        down=torch.stack([2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1],dim=1)
        gyro=self.v[:,3:6]+4*self.noise*torch.randn_like(down)
        down=down+self.noise*torch.randn_like(down)
        theta=((self.offset+self.age)%self.kit.length).float()*(2*math.pi/self.kit.length)
        phase=torch.stack((theta.sin(),theta.cos()),1)
        inp=torch.cat([gyro,down,torch.zeros_like(gyro),phase,p-self.default,v,self.last],dim=1)
        return inp,extra

    def step(self,raw):
        # Compare executed joint motion to the reference, not to a stationary pose.
        before_joint=self.q[:,self.qi].clone()
        before_gyro=self.v[:,3:6].clone()
        self.last.copy_(raw)
        action=(self.default+self.scales*raw).maximum(self.lo).minimum(self.hi)
        self.target.copy_(action)
        if self.group and self.kit.level==2:
            push = (self.age>9) & (torch.rand(self.worlds,device=DEVICE)<.012)
            angle=2*math.pi*torch.rand(self.worlds,device=DEVICE)
            strength=(.0,.09,.13,.22)[self.group]*self.stage.get('severity',1.)
            push=push|((self.age%100)==10)
            self.v[:,:2] += strength*push[:,None]*torch.stack([angle.cos(),angle.sin()],dim=1)
        feet = self.x[:,self.feet,:2].clone()
        wp.capture_launch(self.graph)
        self.age.add_(1)
        z,up = self.q[:,2],self.up[:,self.torso,2,2]
        over = self.overflow != 0
        self.overflow_total += over.sum()
        fail = (z<.42)|(up<.45)|~torch.isfinite(self.q).all(dim=1)|over
        drift = self.v[:,:2].norm(dim=1).clamp_max(2.)
        slide = ((self.x[:,self.feet,:2]-feet).norm(dim=2)*40.).clamp_max(3.)
        tick=(self.offset+self.age-1).clamp_max(self.kit.length-1)
        mae=(self.q[:,self.qi]-self.dance[tick]).abs().mean(1)*57.2957795
        w,x,y,z=self.q[:,3:7].unbind(-1)
        upvec=torch.stack([2*(x*z+w*y),2*(y*z-w*x),1-2*(x*x+y*y)],dim=1)
        angle=(upvec*self.kit.base_up[tick]).sum(-1).clamp(-1,1).acos()*57.2957795
        qangle=lambda d: ((25.-d)/20).clamp(0.,1.)
        # Dense GPU cues approximate foot load and tangential speed. The CPU
        # selector applies the exact normal-force and contact-point rules.
        feet_z=self.x[:,self.feet,2]
        contact=feet_z<(.048+self.floor_raise)
        expected=self.kit.stance[tick]
        timing=(expected==contact).float().mean(-1)
        slip=(((.15-slide)/.12).clamp(0,1)*contact*expected).sum(1)/expected.sum(1).clamp_min(1)
        grade=.45*qangle(mae)+.20+.15*qangle(angle)+.10*timing+.10*slip
        # Drift and action slew are training costs only.
        wander=self.q[:,:2].norm(dim=1)
        reward=4.*grade-.33*drift-.16*(wander-.25).clamp(0.,2.)-.20*(action-self.previous).abs().mean(1)
        # Position in the horizontal pelvis frame. Keep height relative to the
        # pelvis so a straight knee cannot pass as the same pose.
        rel=self.x[:,self.feet,:]-self.q[:,None,:3]
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        c,s=yaw.cos()[:,None],yaw.sin()[:,None]
        loc=torch.stack((c*rel[:,:,0]+s*rel[:,:,1],c*rel[:,:,1]-s*rel[:,:,0],rel[:,:,2]),2)
        delta=loc-self.kit.feet[tick]
        foot_err=delta.norm(dim=2).mean(1)
        width_err=((loc[:,0,1]-loc[:,1,1])-(self.kit.feet[tick,0,1]-self.kit.feet[tick,1,1])).abs()
        knee_err=(self.q[:,self.qi[[3,9]]]-self.dance[tick][:,[3,9]]).abs().mean(1)
        leg_err=(self.q[:,self.qi[:12]]-self.dance[tick,:12]).abs().mean(1)
        swing=((delta[:,:,2].abs()*(~expected).float()).sum(1)).clamp_max(.18)
        # The following costs only affect PPO. The CPU scorer is unchanged.
        reward=reward-4.5*foot_err.clamp_max(.32)-1.55*width_err.clamp_max(.30)-.55*knee_err.clamp_max(1.)-.52*leg_err-3.*swing
        # Track actual travel separately from the moving pelvis frame.
        # Suppress dragging a loaded foot while leaving swing motion free.
        stance_move=((slide*expected.float()).sum(1)/expected.sum(1).clamp_min(1)).clamp_max(.55)
        departure=(wander-.105).clamp(0.,.55)
        away=(self.q[:,:2]*self.v[:,:2]).sum(1)/(wander+.03)
        active=self.age>1
        reward=reward-1.6*departure-.95*away.clamp(0.,1.)-.42*drift-.85*stance_move*active
        # Root, torso and ankle heading in the same initial coordinate frame.
        # Pose starts keep their recorded global heading. Use the shortest arc.
        facing=self.up[:,[self.torso]+self.feet,:,0]
        present=torch.cat([yaw[:,None],torch.atan2(facing[:,:,1],facing[:,:,0])],dim=1)
        goal=self.kit.heading[tick]+self.from_clip[:,None]*self.kit.initial_yaw
        err=present-goal
        wrap=lambda a:torch.atan2(a.sin(),a.cos()).abs()
        relative=wrap(err[:,2:]-err[:,:1]).mean(1)
        world=wrap(err).clamp_max(1.45)
        waist=(self.q[:,self.qi[12]]-self.dance[tick,12]).abs()
        turning=(.70*world[:,2:].mean(1)+.44*world[:,1]+.26*world[:,0]+.47*relative+.52*waist)
        reward=reward-self.kit.heading_weight*turning
        # Per-world changes. Ignore the first two ticks after teleports.
        # Match velocity to the reference during dance. Both holds target rest.
        moving=self.q[:,self.qi]-before_joint
        desired=self.dance[tick]-self.dance[(tick-1).clamp_min(0)]
        hold=((tick<self.kit.stand)|(tick>=self.kit.length-self.kit.stand)).float()
        rate=((moving-desired)*40.).abs().clamp_max(2.5).mean(1)
        gyro_change=(self.v[:,3:6]-before_gyro).abs().clamp_max(1.8).mean(1)
        slew=(action-self.previous).abs().clamp_max(.28).mean(1)
        cost=(.22+.44*hold)*rate+(.24+.34*hold)*gyro_change+1.10*slew
        reward=reward-self.kit.smooth_weight*(self.age>2).float()*cost
        reward=reward-.26*departure-.20*drift
        # The 23 hinge anchors coincide with their body origins in the pinned G1.
        # Match world heights including the base. Do not feed ground truth to the actor.
        dz=(self.x[:,self.kit.height_ids,2]-self.kit.height_targets[tick]).abs()
        zscore=(1.-dz/.10).clamp(0.,1.).mean(1)
        swing_mask=(~expected).float()
        lift=(dz[:,[5,11]]*swing_mask).sum(1).clamp_max(.30)
        # Smooth absolute loss keeps providing a signal beyond the 10 cm scoring range.
        zcost=.95*(1.-zscore)+2.8*dz.clamp_max(.25).mean(1)+3.5*lift
        reward=reward-self.kit.height_weight*zcost
        self.last_zscore=zscore
        reward=torch.where(fail,-3.,reward)
        self.previous.copy_(action)
        success = ((self.age>=self.limit)|(self.age+self.offset>=self.kit.length)) & ~fail
        self.failed_bins.scatter_add_(0,self.bin_id,(fail & self.from_clip).float())
        self.tries_bins.scatter_add_(0,self.bin_id,((fail|success)&self.from_clip).float())
        done = fail|success
        post, post_aux = self.observe()
        post = torch.nan_to_num(post,nan=0.,posinf=0.,neginf=0.)
        post_aux = torch.nan_to_num(post_aux,nan=0.,posinf=0.,neginf=0.)
        self.reset(done)
        now, now_aux = self.observe()
        return (post,post_aux,reward,fail,success,torch.where(done[:,None],now,post),
                torch.where(done[:,None],now_aux,post_aux))
