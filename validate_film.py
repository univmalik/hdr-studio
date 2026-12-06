"""Film parity, grain, GPU-frame identity and settings validation checks."""
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
ROOT=Path(__file__).parent
_dll=os.add_dll_directory(str(ROOT/'ffmpeg-9.1-full_build-shared'/'bin'))
from engine_loader import hdr_engine
from colour import configure,GRADE_DEFAULTS
from film import defaults,validate_film,set_film,reference

LUMA=np.array([.2627,.678,.0593],np.float32)
def hlg(nits):
    display=np.maximum(nits/1000,0);y=np.maximum(display@LUMA,1e-12)
    s=display/y[...,None]**(1-1/1.2)
    return np.where(s<=1/12,np.sqrt(3*s),.17883277*np.log(np.maximum(12*s-.28466892,1e-12))+.55991073)

def main(source):
    report={'parity':[],'checks':[]}
    def passed(name):report['checks'].append(name);print('PASS',name,flush=True)
    d=hdr_engine.Decoder(source);configure(d,4)
    def render(encoded,film,frame=0):
        set_film(d,film);h,w=encoded.shape[:2]
        rgba=np.ones((h,w,4),np.float32);rgba[...,:3]=encoded
        return np.frombuffer(d.read_film_test(rgba.tobytes(),w,h,frame),np.float16).reshape(h,w,4)[...,:3].astype(np.float32)
    def compare(name,encoded,film):
        actual=hlg(render(encoded,film));expected=reference(encoded,film)
        diff=np.abs(actual-expected)*1023
        result=dict(case=name,stock=film['stock'],treatment=film['treatment'],mean=float(diff.mean()),p99=float(np.percentile(diff,99)),maximum=float(diff.max()))
        report['parity'].append(result);print('PARITY',json.dumps(result),flush=True)
        assert result['mean']<2 and result['p99']<8,result
    ramp=np.linspace(-.025,1.05,1024,dtype=np.float32)
    neutral=np.repeat(ramp[None,:,None],3,axis=2).repeat(64,axis=0)
    patches=np.empty((192,768,3),np.float32)
    colors=np.array([[.1,.1,.1],[.415275]*3,[.8]*3,[.9,.2,.12],[.15,.6,.2],[.1,.25,.8],[.8,.65,.3],[.75,.4,.3]],np.float32)
    for j,c in enumerate(colors):patches[:,j*96:(j+1)*96]=c
    impulse=np.full((160,768,3),.1,np.float32);impulse[50:110,370:390]=1.;impulse[:,0]=.95
    for stock,treatment in [('gold200','balanced'),('gold200','shadow_open'),('ektar100','balanced')]:
        f=defaults(stock);f.update(treatment=treatment,grain_enabled=False)
        for name,encoded in [('neutral ramp',neutral),('color patches',patches),('bright edges',impulse)]:compare(name,encoded,f)
    passed('Both stocks and Gold shadow-open match CPU reference ramps, colors and mirrored edges')
    ffmpeg=ROOT/'ffmpeg-9.1-full_build-shared'/'bin'/'ffmpeg.exe'
    for second in (0,3,7):
        raw=subprocess.check_output([str(ffmpeg),'-v','error','-ss',str(second),'-i',source,'-vf','scale=960:540','-frames:v','1','-pix_fmt','gbrpf32le','-f','rawvideo','pipe:1'],creationflags=subprocess.CREATE_NO_WINDOW)
        planes=np.frombuffer(raw,np.float32).reshape(3,540,960);encoded=np.stack((planes[2],planes[0],planes[1]),axis=-1)
        for stock,treatment in [('gold200','balanced'),('gold200','shadow_open'),('ektar100','balanced')]:
            f=defaults(stock);f.update(treatment=treatment,grain_enabled=False);compare(f'DJI {second}s',encoded,f)
    passed('Representative DJI frames match each reference film pipeline')
    flat=np.full((96,3840,3),.415275,np.float32)
    for stock in ('gold200','ektar100'):
        f=defaults(stock);base=dict(f,grain_enabled=False);clean=render(flat,base)
        image=render(flat,f,42);again=render(flat,f,42);other=render(flat,f,43)
        assert np.array_equal(image,again) and not np.array_equal(image,other)
        noise=image-clean;assert np.isfinite(image).all() and image.min()>=0 and image.max()<=1000
        assert abs(float(noise.mean()))<.5 and float(noise.std())>.001
        signal=reference(flat,f);scene=np.where(signal<=.5,signal*signal/3,(np.exp((signal-.55991073)/.17883277)+.28466892)/12)
        reference_nits=1000*scene*np.maximum(scene@LUMA,1e-12)[...,None]**.2
        reference_noise=reference_nits-clean
        std=noise.std(axis=(0,1));ref_std=reference_noise.std(axis=(0,1));ratio=std/ref_std
        corr=np.corrcoef(noise.reshape(-1,3).T);ref_corr=np.corrcoef(reference_noise.reshape(-1,3).T)
        lag=np.mean(noise[:,:-1]*noise[:,1:],axis=(0,1))/std**2
        ref_lag=np.mean(reference_noise[:,:-1]*reference_noise[:,1:],axis=(0,1))/ref_std**2
        assert np.all((ratio>.85)&(ratio<1.15)),(stock,ratio)
        assert np.max(np.abs(corr-ref_corr))<.08,(stock,corr,ref_corr)
        assert np.max(np.abs(lag-ref_lag))<.08,(stock,lag,ref_lag)
        report.setdefault('grain',[]).append(dict(stock=stock,nit_std=std.tolist(),reference_std_ratio=ratio.tolist(),correlation=corr.tolist(),horizontal_correlation=lag.tolist()))
    passed('Grain is finite, correlated and repeatable by absolute frame, with fresh noise on the next frame')
    effects_input=np.repeat(impulse[:64],5,axis=1)
    for stock,treatment in [('gold200','balanced'),('gold200','shadow_open'),('ektar100','balanced')]:
        f=defaults(stock);f.update(treatment=treatment,grain_enabled=False)
        compare('4K bright edges',effects_input,f)
    f=defaults('gold200');f['grain_enabled']=False;baseline=render(effects_input,f)
    for key,value in [('halation_enabled',False),('acutance_enabled',False),('softness',0),('bloom_enabled',True),('vignette_enabled',True)]:
        test=dict(f);test[key]=value;image=render(effects_input,test)
        assert np.isfinite(image).all() and image.min()>=0 and image.max()<=1000
        assert float(np.abs(image-baseline).mean())>1e-6,key
    passed('Halation, softness, acutance, bloom and vignette change finite bounded output')
    for stock in ('gold200','ektar100'):
        for effect in ('halation','grain','acutance'):
            f=defaults(stock);f[effect]=0;zero=render(impulse,f)
            f[effect]=200;f[effect+'_enabled']=False;assert np.array_equal(zero,render(impulse,f))
    passed('Zero strengths and disabled effect switches are equivalent for both stocks')
    for field,value in [('halation',float('nan')),('stock','wrong'),('seed',-1),('grain_enabled',1),('vignette_feather',0)]:
        bad=defaults('gold200');bad[field]=value
        try:validate_film(bad,4)
        except ValueError:pass
        else:raise AssertionError(field)
    try:validate_film(defaults('ektar100'),1)
    except ValueError:pass
    else:raise AssertionError('Wrong recording profile accepted')
    assert validate_film(json.loads(json.dumps(defaults('gold200'))),4)==defaults('gold200')
    passed('Film settings validate ranges, types, profile and JSON round trips')
    del d;gc.collect()
    d=hdr_engine.Decoder(source);configure(d,4);assert d.next()
    neutral_master=d.read_master();set_film(d,defaults('ektar100'));d.set_bypass(True)
    assert d.read_master()==neutral_master;d.set_bypass(False)
    changed=d.read_master();position=d.position;assert d.seek(position);assert d.read_master()==changed
    passed('Before grade retains original neutral output; production seeking reproduces grain')
    del d;gc.collect()
    performance=[]
    for stock in ('none','gold200','ektar100'):
        d=hdr_engine.Decoder(source);configure(d,4,film=defaults(stock));assert d.next()
        # Explicit readback measures completed GPU work, then check the production path separately.
        begin=time.perf_counter();d.read_master();elapsed=time.perf_counter()-begin
        performance.append(dict(stock=stock,full_frame_ms=elapsed*1000))
        del d;gc.collect()
    report['performance']=performance
    (ROOT/'film-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':main(sys.argv[1])
