"""Export integration checks: audio, trimming, CQ, cancellation and overwrite safety."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from fractions import Fraction
ROOT=Path(__file__).parent;BIN=ROOT/'ffmpeg-9.1-full_build-shared'/'bin'
from colour import GRADE_DEFAULTS
from film import defaults as film_defaults
def probe(p):return json.loads(subprocess.check_output([str(BIN/'ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(p)],creationflags=subprocess.CREATE_NO_WINDOW))
def main(source,stock='none'):
    folder=Path(tempfile.mkdtemp(prefix='workflow-',dir=ROOT));info=probe(source);v=next(s for s in info['streams'] if s['codec_type']=='video');fps=Fraction(v['avg_frame_rate']);frames=int(v['nb_frames']);report=[]
    def job(name,start,end,quality=-1,cancel=False):
        out=folder/(name+'.mp4');marker=folder/(name+'.cancel');settings=folder/(name+'.json');settings.write_text(json.dumps(dict(version=2,film=film_defaults(stock),source=source,target=str(out),profile=4,grade=GRADE_DEFAULTS,bitrate=75,quality=quality,in_frame=start,out_frame=end,cancel_file=str(marker))))
        p=subprocess.Popen([sys.executable,str(ROOT/'export_worker.py'),str(settings)],stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        log=[]
        for line in p.stdout:
            data=json.loads(line);log.append(data)
            if cancel and data.get('frames',0)>=15:marker.touch()
        err=p.stderr.read();p.wait(timeout=180)
        if cancel:assert p.returncode==2 and not out.exists(),(log,err)
        else:assert p.returncode==0 and out.exists(),(log,err)
        return out,log
    full,full_log=job('DJI-full-HLG',0,frames);fullprobe=probe(full)
    assert any(s['codec_type']=='audio' for s in fullprobe['streams'])
    def audio_hash(path):return subprocess.check_output([str(BIN/'ffmpeg.exe'),'-v','error','-i',str(path),'-map','0:a:0','-c','copy','-f','hash','-hash','sha256','pipe:1'],creationflags=subprocess.CREATE_NO_WINDOW)
    assert audio_hash(source)==audio_hash(full)
    report.append('Full-length export retains original audio packets unchanged');print('PASS',report[-1],flush=True)
    trim,_=job('DJI-trim-CQ-HLG',60,120,20);result=probe(trim);video=next(s for s in result['streams'] if s['codec_type']=='video');audio=next(s for s in result['streams'] if s['codec_type']=='audio')
    assert int(video['nb_frames'])==60
    assert abs(float(video['duration'])-60/float(fps))<1/float(fps)
    assert abs(float(audio['duration'])-float(video['duration']))<.025
    assert abs(float(audio.get('start_time',0))-float(video.get('start_time',0)))<.025
    report.append('Trimmed CQ export has exact video frames and audio within one AAC frame');print('PASS',report[-1],flush=True)
    _,_=job('cancelled',0,frames,cancel=True)
    assert not list(folder.glob('*.partial.mp4'))
    report.append('Cancellation leaves no final output or partial files');print('PASS',report[-1],flush=True)
    settings=folder/'overwrite.json';settings.write_text(json.dumps(dict(source=source,target=str(trim),profile=4,grade=GRADE_DEFAULTS,bitrate=75,cancel_file=str(folder/'unused'))));size=trim.stat().st_size
    result=subprocess.run([sys.executable,str(ROOT/'export_worker.py'),str(settings)],capture_output=True,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
    assert result.returncode==1 and trim.stat().st_size==size
    report.append('Existing export refused without overwriting');print('PASS',report[-1],flush=True)
    measured=[entry['fps'] for entry in full_log if 'fps' in entry]
    (ROOT/('workflow-results.json' if stock=='none' else f'film-{stock}-workflow-results.json')).write_text(json.dumps({'folder':str(folder),'stock':stock,'checks':report,'encoding_fps':measured[-1] if measured else None,'example':str(full)},indent=2))
    print('EXAMPLE',full,flush=True)
if __name__=='__main__':main(str(Path(sys.argv[1]).resolve()),sys.argv[2] if len(sys.argv)>2 else 'none')
