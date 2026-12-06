"""Numerical GPU tests, including the actual encoded HLG pixel values."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import numpy as np
ROOT=Path(__file__).parent
BIN=ROOT/'ffmpeg-9.1-full_build-shared'/'bin'
_dll=os.add_dll_directory(str(BIN))
from engine_loader import hdr_engine
from colour import configure,GRADE_DEFAULTS,dlog_transform

def main(source):
    folder=Path(tempfile.mkdtemp(prefix='validation-',dir=ROOT))
    report={'folder':str(folder),'checks':[]}
    def passed(name):report['checks'].append(name);print('PASS',name,flush=True)
    curve,matrix=dlog_transform()
    assert np.all(np.diff(curve)>=0)
    assert np.allclose(np.array(matrix).reshape(3,3).sum(axis=1),1,atol=1e-6)
    passed('Camera curve monotonicity and neutral-preserving matrix')
    probe=json.loads(subprocess.check_output([str(BIN/'ffprobe.exe'),'-v','error','-show_streams','-of','json',source],creationflags=subprocess.CREATE_NO_WINDOW))
    v=next(x for x in probe['streams'] if x['codec_type']=='video')
    h,w=v['height'],v['width']
    d=hdr_engine.Decoder(source);configure(d,4);assert d.next()
    baseline=np.frombuffer(d.read_master(),dtype=np.float16).reshape(h,w,4)[...,:3].astype('float32')
    assert np.isfinite(baseline).all() and baseline.min()>=0 and baseline.max()<=1000
    values=[.5,.1,1.2,1.2,.4,-.5,.5,.5,.3,7200,.2,.5]
    deltas=[]
    for i,value in enumerate(values):
        grade=GRADE_DEFAULTS.copy();grade[i]=value;d.set_grade(grade)
        image=np.frombuffer(d.read_master(),dtype=np.float16).reshape(h,w,4)[...,:3].astype('float32')
        assert np.isfinite(image).all() and image.min()>=0 and image.max()<=1000
        delta=float(np.mean(np.abs(image-baseline)));deltas.append(delta)
        assert delta>1e-5,(i,delta)
    report['control_mean_nit_deltas']=deltas;passed('All 12 controls visibly affect finite, bounded GPU master values')
    d.set_bypass(True)
    before=np.frombuffer(d.read_master(),dtype=np.float16).reshape(h,w,4)[...,:3].astype('float32')
    assert np.array_equal(before,baseline);passed('Before-grade comparison retains the camera and delivery transforms')
    del d
    d=hdr_engine.Decoder(source);configure(d,4);assert d.next()
    output=folder/'native-HLG.mp4';d.start_export(str(output),75,-1);start=time.perf_counter()
    for i in range(120):
        if i:assert d.next()
        d.encode_current()
    d.finish_export();report['export_fps']=120/(time.perf_counter()-start)
    assert d.cpu_readbacks==0;passed('GPU decode, grade and NVENC export with zero frame readbacks')
    out=json.loads(subprocess.check_output([str(BIN/'ffprobe.exe'),'-v','error','-show_streams','-of','json',str(output)],creationflags=subprocess.CREATE_NO_WINDOW))['streams'][0]
    for key,value in {'codec_name':'hevc','profile':'Main 10','pix_fmt':'yuv420p10le','color_space':'bt2020nc','color_transfer':'arib-std-b67','color_primaries':'bt2020','color_range':'tv','nb_frames':'120','avg_frame_rate':v['avg_frame_rate']}.items():assert out[key]==value,(key,out.get(key),value)
    passed('Main10, Rec.2020 HLG tags, exact frame count and source frame rate')
    raw=subprocess.check_output([str(BIN/'ffmpeg.exe'),'-v','error','-i',str(output),'-frames:v','1','-pix_fmt','yuv420p10le','-f','rawvideo','pipe:1'],creationflags=subprocess.CREATE_NO_WINDOW)
    pixels=np.frombuffer(raw,dtype='<u2').astype('float32');actual_y=pixels[:h*w].reshape(h,w)
    display=baseline/1000;yd=np.maximum(display@np.array([.2627,.678,.0593]),1e-10)
    scene=display/yd[...,None]**(1-1/1.2)
    signal=np.where(scene<=1/12,np.sqrt(3*scene),.17883277*np.log(np.maximum(12*scene-.28466892,1e-10))+.55991073)
    signal=np.clip(signal,0,1);y=signal@np.array([.2627,.678,.0593]);expected_y=np.round(64+876*y)
    report['luma_mean_code_error']=float(np.mean(np.abs(expected_y-actual_y)))
    assert report['luma_mean_code_error']<5,report['luma_mean_code_error']
    c=signal.reshape(h//2,2,w//2,2,3).mean(axis=(1,3));cy=c@np.array([.2627,.678,.0593])
    expected_u=np.round(512+896*(c[...,2]-cy)/1.8814);expected_v=np.round(512+896*(c[...,0]-cy)/1.4746)
    n=h*w//4;actual_u=pixels[h*w:h*w+n].reshape(h//2,w//2);actual_v=pixels[h*w+n:].reshape(h//2,w//2)
    report['chroma_mean_code_error']=[float(np.mean(np.abs(expected_u-actual_u))),float(np.mean(np.abs(expected_v-actual_v)))]
    assert max(report['chroma_mean_code_error'])<5,report['chroma_mean_code_error']
    passed('Decoded export pixels agree with HLG reference computed from preview master')
    for profile in (1,2,3):
        configure(d,profile);data=np.frombuffer(d.read_master(),dtype=np.float16)
        assert np.isfinite(data).all()
    passed('Rec.709, HLG and PQ source paths produce finite results')
    assert d.seek(5);assert abs(d.position-5)<1/float(60000/1001)+.001;passed('Frame-accurate seeking')
    (ROOT/'validation-results.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main(sys.argv[1])
