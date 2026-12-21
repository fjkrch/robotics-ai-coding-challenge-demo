from pathlib import Path
import subprocess as sp,re,json,shutil
D=Path.home()/'Downloads/G1-Temple-R2-20261215'
B=Path('build/temple34')
ff=next(Path('build/media-tools/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
out={}
for video,expected in [('Temple-R2-Comparison.mp4',1360),('Temple-R2-Domain-Randomization.mp4',2320)]:
 p=sp.run([ff,'-hide_banner','-nostats','-xerror','-i',B/video,'-map','0:v','-f','null','-'],capture_output=True,text=True,check=True)
 frames=int(re.findall(r'frame=\s*(\d+)',p.stderr)[-1])
 print(video,frames,expected,flush=True)
 assert frames==expected and '40 fps' in p.stderr and 'h264' in p.stderr and 'yuv420p' in p.stderr
 out[video]={'decoded_frames':frames,'fps':40,'duration_s':frames/40,'format':'H.264, yuv420p','full_decode':'PASS'}
for i,(video,tm) in enumerate([('Temple-R2-Comparison.mp4','6.95'),('Temple-R2-Domain-Randomization.mp4','41.1'),('Temple-R2-Domain-Randomization.mp4','14')],1):
 sp.run([ff,'-y','-loglevel','error','-ss',tm,'-i',B/video,'-frames:v','1',B/f'frame{i}.png'],check=True)
for v in out:shutil.copyfile(B/v,D/v)
(D/'Evaluation/video-checks.json').write_text(json.dumps(out,indent=2))
