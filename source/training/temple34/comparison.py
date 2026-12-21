from pathlib import Path
import subprocess as sp,json,sys,concurrent.futures
from PIL import Image,ImageDraw,ImageFont
from functools import lru_cache
project=Path(__file__).resolve().parents[2]
build=project/'build/temple34'
renders=build/'renders'
ff=next((project/'build/media-tools/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
dest=Path.home()/'Downloads/G1-Temple-R2-20261215'
ev=dest/'Evaluation'
ref=project/'build/temple-preview-34s/Temple-R2-Original-vs-G1-GMR-34s.mp4'
D='#0d1823'; muted='#aec5d4'; line='#294254'; white='#f5f8fa'; teal='#6be4c5'; amber='#ffd090'; blue='#99c8ff'; red='#ff978d'
names=['selected','latest']
@lru_cache(None)
def font(size,bold):return ImageFont.truetype('C:/Windows/Fonts/'+('seguisb' if bold else 'segoeui')+'.ttf',size)
def txt(d,x,y,text,size=22,color=white,bold=True,anchor='lm',maxw=None):
 f=font(size,bold)
 if maxw is not None:
  while d.textlength(text,font=f)>maxw:
   size-=1;f=font(size,bold)
  assert size>=15,(text,size)
 d.text((x,y),text,font=f,fill=color,anchor=anchor)
def data(model,typ):return json.loads((ev/f'{model}-{typ}.json').read_text())
def get(model,typ,idx):
 r=data(model,typ)['runs'][idx]
 assert r['track']=='track_'+str(idx)
 run=[s for s in data(model,'runtime')['runs'] if s['suite']==typ and s['environment']==r['condition']['label'] and s['start_tick']==r['start_tick']][0]
 assert run['technical']==r['technical']
 return r,run['max_displacement_m'],renders/f'{model}-{typ}-{idx}.mp4'
def pos(col):return 14+col*476
def top(d,title,right):
 txt(d,14,31,'G1   /   TEMPLE    +    R2',22,teal)
 d.line((271,17,271,45),line,width=2)
 txt(d,296,30,title,30,white)
 txt(d,1906,31,right,21,muted,True,'rm')
 d.line((14,62,1906,62),line,width=2)
def encode(inputs,graph,end,frames,path):
 cmd=[str(ff),'-y','-nostdin','-hide_banner','-loglevel','error','-filter_complex_threads','4']
 for v in inputs:cmd+=['-threads','2','-i',str(v)]
 graph.append(f'[{end}]format=yuv420p,setsar=1,fps=40[out]')
 cmd+=['-filter_complex',';'.join(graph),'-map','[out]','-an','-frames:v',str(frames),'-map_metadata','-1','-c:v','libx264','-preset','veryfast','-crf','16','-threads','5','-movflags','+faststart',str(path)]
 sp.run(cmd,check=True)
 print(path,frames,path.stat().st_size,flush=True)
def main():
 im=Image.new('RGB',(1920,1080),D);d=ImageDraw.Draw(im)
 top(d,'Original motion and two trained policies','MUJOCO SIMULATION     /     STANDING START     /     34 s')
 inputs=[build/'primary.png',ref];g=['[0:v]loop=loop=1364:size=1:start=0,settb=expr=1/40,setpts=N,fps=40,format=yuv420p[canvas]','[1:v]split=2[human][gmr]']
 cur='canvas'
 for row,model in enumerate(names):
  y=108+480*row
  color=[teal,blue][row]
  src=['human','gmr'][row]
  txt(d,14,y-24,['Original dancer','GMR target'][row],22,white)
  txt(d,471,y-24,['SOURCE','REFERENCE'][row],17,amber,True,'rm')
  g.append(f'[{src}]crop=936:928:{[16,968][row]}:60,scale=436:432:flags=lanczos,setsar=1,pad=464:432:14:0:color=0x0d1823[p{row}0]')
  for col,idx in enumerate([0,4,8],1):
   r,drift,p=get(model,'standard',idx)
   assert r['stop_reason']=='clip_complete' and r['total_frames']==1360
   x=pos(col)
   desc=['Flat','Practice A','Practice B'][col-1]
   txt(d,x+6,y-24,['Step 30','Step 3310'][row]+'   /   '+desc,21,color)
   txt(d,x+458,y-24,f"{r['technical']:.2f}    \u00b7    {drift:.2f} m",20,white,True,'rm')
   g.append(f'[{len(inputs)}:v]setsar=1[p{row}{col}]');inputs.append(p)
  for j in range(4):
   new=f'a{row}{j}'
   g.append(f'[{cur}][p{row}{j}]overlay=x={pos(j)}:y={y}:eof_action=repeat[{new}]')
   cur=new
 txt(d,14,1047,'Each panel shows the run score and peak horizontal displacement from the start.',20,muted,False)
 txt(d,1906,1047,'Flat ground     /     A  10 mm terrain     /     B  16 mm terrain',20,amber,True,'rm')
 d.rectangle((14,1070,1905,1073),fill=line)
 im.save(inputs[0])
 g.append(f'[{cur}]drawbox=x=14:y=1070:w=1892:h=4:color=0x294254:t=fill[f]')
 encode(inputs,g,'f',1360,build/'Temple-R2-Comparison.mp4')
def second(seg):
 first=seg==0
 frames=1360 if first else 320
 im=Image.new('RGB',(1920,800),D);d=ImageDraw.Draw(im)
 start=[0,332,680,1028][seg]
 title='Extra seeds from standing' if first else f'Practice B from the {start/40:g} s pose'
 top(d,title,f'MUJOCO SIMULATION    /    DOMAIN RANDOMIZATION     /     {seg+1} OF 4')
 inputs=[build/f'condition-{seg}.png']
 graph=[f'[0:v]loop=loop={frames+4}:size=1:start=0,settb=expr=1/40,setpts=N,fps=40,format=yuv420p[canvas]']
 cur='canvas'
 for j in range(4):
  model=names[j//2];color=[teal,blue][j//2]
  typ='extra' if first or j%2 else 'standard'
  idx=(4*(j%2) if first else (8 if typ=='standard' else 4)+seg)
  r,drift,path=get(model,typ,idx)
  assert r['start_tick']==start
  sc=r['condition']
  title=('Step 30' if j<2 else 'Step 3310')+'    /    '+sc['label']
  x=pos(j)
  label='Extra seeds' if typ=='extra' else 'Standard seeds'
  txt(d,x+6,91,title,23,color);txt(d,x+458,91,label,19,muted,True,'rm')
  txt(d,x+6,128,f"Domain {sc['domain_seed']}    \u00b7    Terrain {sc['terrain_seed']}",18,muted,False)
  fail=r['stop_reason']!='clip_complete'
  t=r['completed_frames']/40
  status=f'Balance lost after {t:.2f} s' if fail else f'Completed {t:g} s'
  txt(d,x+6,614,status,22,red if fail else color)
  txt(d,x+458,614,f"{r['technical']:.2f} / 100",21,white,True,'rm')
  txt(d,x+6,649,'Peak horizontal displacement',19,muted,False)
  txt(d,x+458,649,f'{drift:.2f} m',20,white,True,'rm')
  graph.append(f'[{j+1}:v]tpad=stop_mode=clone:stop={frames},trim=end_frame={frames},setpts=PTS-STARTPTS[p{j}]')
  graph.append(f'[{cur}][p{j}]overlay=x={x}:y=150:eof_action=repeat[z{j}]')
  cur=f'z{j}'
  if fail:
   threshold=r['policy_inferences']-1
   graph.append(f"[{cur}]drawbox=x={x}:y=150:w=464:h=432:color=0xff7b70:t=5:enable='gte(t,{threshold/40.})'[warn{j}]")
   cur='warn'+str(j)
  inputs.append(path)
 d.line((14,683,1906,683),line,width=2)
 if first:
  txt(d,14,716,'A     Friction 0.82    /    Mass +4%    /    Gain 0.93    /    Noise 0.012 rad    /    Push 0.13 m/s    /    Terrain up to 10 mm',22,muted)
  txt(d,14,762,'B     Friction 0.65    /    Mass +8%    /    Gain 0.87    /    Noise 0.018 rad    /    Push 0.22 m/s    /    Terrain up to 16 mm',22,amber)
 else:
  txt(d,14,716,'The first 8 seconds of each restart are shown. Red borders mark the final simulated frame after loss of balance.',22,amber)
  txt(d,14,762,'Scores, completion times and peak displacement cover each full trial. The camera follows the pelvis.',21,muted,False)
 im.save(inputs[0])
 encode(inputs,graph,cur,frames,build/f'trial-{seg}.mp4')
def extra():
 for i in range(4):second(i)
 (build/'parts.txt').write_text(''.join("file 'trial-%s.mp4'\n"%j for j in range(4)),encoding='ascii')
 sp.run([str(ff),'-loglevel','error','-y','-f','concat','-safe','1','-i',str(build/'parts.txt'),'-map','0:v','-an','-c','copy','-movflags','+faststart',str(build/'Temple-R2-Domain-Randomization.mp4')],check=True)
if __name__=='__main__':
 with concurrent.futures.ThreadPoolExecutor(2) as pool:
  a=pool.submit(main);b=pool.submit(extra);a.result();b.result()
