"""Isolated GPU export job; promotes an output only after successful verification."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid
from fractions import Fraction

ROOT=Path(__file__).parent
FLAGS=getattr(subprocess,'CREATE_NO_WINDOW',0)
BIN=ROOT/'ffmpeg-9.1-full_build-shared'/'bin'
_dll=os.add_dll_directory(str(BIN))
from engine_loader import hdr_engine
from colour import configure
from film import validate_film

def event(**data): print(json.dumps(data),flush=True)
def probe(path):
    p=subprocess.run([str(BIN/'ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(path)],capture_output=True,text=True,check=True,creationflags=FLAGS)
    return json.loads(p.stdout)

def run(settings_path):
    job=json.loads(Path(settings_path).read_text())
    if job.get('version',1) not in (1,2):raise ValueError('Unsupported export job version.')
    film=validate_film(job.get('film') if job.get('version',1)==2 else None,int(job['profile']))
    source=Path(job['source']).resolve(strict=True)
    target=Path(job['target']).resolve()
    if target.exists() or source==target: raise ValueError('Choose a new output filename; existing files are never overwritten.')
    cancel=Path(job['cancel_file'])
    def check_cancel():
        if cancel.exists(): raise InterruptedError('Export cancelled')
    token=uuid.uuid4().hex
    video=target.parent/f'.{target.stem}.{token}.video.partial.mp4'
    mux=target.parent/f'.{target.stem}.{token}.mux.partial.mp4'
    d=None
    try:
        check_cancel()
        info=probe(source)
        stream=next(s for s in info['streams'] if s['codec_type']=='video' and not s.get('disposition',{}).get('attached_pic'))
        if stream.get('pix_fmt') not in ('yuv420p','yuv420p10le') or stream.get('color_range')!='tv': raise ValueError('Only limited-range 8/10-bit 4:2:0 inputs are supported.')
        rate=Fraction(stream['avg_frame_rate'])
        if rate<=0 or Fraction(stream['r_frame_rate'])!=rate: raise ValueError('This version requires constant-frame-rate footage.')
        duration=float(stream.get('duration',info['format']['duration']))
        start=max(0,int(job.get('in_frame',0)))
        end=int(job.get('out_frame',round(duration*float(rate))))
        if end<=start: raise ValueError('The trim range is empty.')
        total=end-start
        profile=int(job['profile'])
        if profile not in (1,2,3,4): raise ValueError('Confirm a source profile before export.')
        event(phase='Preparing NVIDIA engine',percent=0)
        d=hdr_engine.Decoder(str(source));configure(d,profile,job['grade'],film)
        check_cancel()
        has_frame=d.seek(start/float(rate)) if start else d.next()
        d.start_export(str(video),int(job['bitrate']),int(job.get('quality',-1)))
        clock=time.perf_counter()
        while has_frame and d.export_count<total:
            check_cancel();d.encode_current()
            count=d.export_count
            if count%15==0:
                event(phase='Encoding HLG',frames=count,total=total,percent=min(94,count/total*94),fps=count/max(time.perf_counter()-clock,.001))
            if count>=total: break
            has_frame=d.next()
        if d.export_count!=total: raise ValueError(f'Source ended early: {d.export_count} of {total} requested frames.')
        d.finish_export()
        frames=d.export_count
        if d.cpu_readbacks: raise RuntimeError('Unexpected CPU frame readback during export')
        d=None;gc.collect();check_cancel()
        event(phase='Retaining audio',percent=95)
        audio=next((s for s in info['streams'] if s['codec_type']=='audio'),None)
        trimmed=start!=0 or end!=round(duration*float(rate))
        args=[str(BIN/'ffmpeg.exe'),'-hide_banner','-loglevel','error','-nostdin','-n','-i',str(video)]
        if start: args+=['-ss',str(start/float(rate))]
        args+=['-i',str(source),'-map','0:v:0','-map','1:a:0?','-c:v','copy']
        args+=['-c:a','copy'] if not trimmed and (not audio or audio['codec_name'] in ('aac','mp3','alac','ac3','eac3')) else ['-c:a','aac','-b:a','320k']
        if trimmed: args+=['-t',str(frames/float(rate))]
        args+=['-map_metadata','1','-map_chapters','-1','-movflags','+faststart','-tag:v','hvc1',str(mux)]
        if profile==4:
            args[-1:-1]=['-metadata','comment=Action 6 D-Log M HDR approximation: LUT-derived transform with artistic 3-stop highlight expansion; not a measured camera IDT. Rec.2100 HLG, 1000-nit master, 203-nit reference white.']
        # stderr goes to a file to avoid a pipe filling during a long remux.
        log=Path(settings_path).parent/'mux.log'
        with log.open('w') as err:
            p=subprocess.Popen(args,stdout=subprocess.DEVNULL,stderr=err,creationflags=FLAGS)
            try:
                while p.poll() is None:
                    check_cancel();time.sleep(.1)
            except BaseException:
                p.terminate();p.wait();raise
        if p.returncode: raise RuntimeError(log.read_text()[-3000:] or 'Audio mux failed')
        check_cancel();event(phase='Verifying output',percent=98)
        result=probe(mux)
        v=next(s for s in result['streams'] if s['codec_type']=='video')
        expected={'codec_name':'hevc','profile':'Main 10','pix_fmt':'yuv420p10le','color_primaries':'bt2020','color_transfer':'arib-std-b67','color_space':'bt2020nc','color_range':'tv','width':stream['width'],'height':stream['height']}
        for k,value in expected.items():
            if v.get(k)!=value: raise ValueError(f'Export verification failed: {k} = {v.get(k)!r}, expected {value!r}')
        if int(v.get('nb_frames',-1))!=frames or Fraction(v['avg_frame_rate'])!=rate: raise ValueError('Export frame count or timing mismatch')
        if audio and not any(s['codec_type']=='audio' for s in result['streams']): raise ValueError('Audio missing from export')
        check_cancel()
        # Windows rename is atomic and refuses to replace an existing destination.
        os.rename(mux,target)
        event(phase='Complete',percent=100,path=str(target),frames=frames)
    finally:
        d=None;gc.collect()
        for path in (video,mux):
            path.unlink(missing_ok=True)

if __name__=='__main__':
    try: run(sys.argv[1])
    except InterruptedError as e: event(cancelled=True,error=str(e));sys.exit(2)
    except Exception as e: event(error=str(e));sys.exit(1)
