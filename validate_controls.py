"""Exercise every live control through Qt signals and compare rendered preview pixels.

No test calls apply_grade: the normal signal/timer path must update the image.
"""
import json
from pathlib import Path
import sys
import time
import numpy as np
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
from editor import Window,ROOT,FILM_GROUPS,CONTROLS
from film import defaults,validate_film

def main(source):
    app=QApplication([]);w=Window();w.setWindowTitle('HDR Studio - live controls verification');w.show()
    errors=[];w.message=lambda e:errors.append(str(e));report={'cases':[]}
    def settle():
        deadline=time.monotonic()+5
        while w.grade_timer.isActive():
            QTest.qWait(20)
            assert time.monotonic()<deadline,'Grading update did not complete'
        QTest.qWait(20)
        assert not errors,errors
        assert w._applied_film==w.films(),('Displayed settings were not applied',w._applied_film,w.films())
    def image():
        settle();d=w.decoder;reads=d.cpu_readbacks;raw=d.read_preview();assert d.cpu_readbacks==reads+1
        width,height=d.preview_size
        pixels=np.frombuffer(raw,np.float16).reshape(height,width,4)[...,:3].astype(np.float32)
        assert np.isfinite(pixels).all() and np.max(np.abs(pixels))<64
        return pixels
    def base(stock,**changes):
        values=defaults(stock);values['grain_enabled']=False;values.update(changes)
        w.set_film_settings(values);w.reset_grade();settle()
        assert w.film_checks['bloom_enabled'].isChecked()==values['bloom_enabled']
    def compare(label,change,minimum=1e-6):
        before=image();position=w.decoder.position;reads=w.decoder.cpu_readbacks
        change();settle();assert w.decoder.position==position and w.decoder.cpu_readbacks==reads
        after=image();delta=np.abs(after-before)
        result=dict(stock=w.films()['stock'],control=label,mean_delta=float(delta.mean()),changed_fraction=float(np.mean(delta>0)))
        assert result['mean_delta']>minimum,result
        report['cases'].append(result)
    def spin(key,value):w.film_spins[key].setValue(value)
    try:
        app.processEvents();w.select_video(source);w.film_profile_button.click()
        w.seek_to(min(430,w.frames-2));settle()
        compare('select Gold 200',lambda:w.film_stock.setCurrentIndex(1),.001)
        compare('select Ektar 100',lambda:w.film_stock.setCurrentIndex(2),.001)
        compare('select None',lambda:w.film_stock.setCurrentIndex(0),.001)
        w.film_stock.setCurrentIndex(1);settle()
        compare('Gold shadow-open',lambda:w.film_treatment.setCurrentIndex(1),.001)
        for stock in ('gold200','ektar100'):
            for key,lo,hi,extra in [
                ('grain',0,1000,{'grain_size':2}),
                ('grain_size',.5,4,{'grain':500,'grain_enabled':True}),
                ('halation',0,1000,{}),
                ('halation_size',.25,4,{'halation':500}),
                ('acutance',0,1000,{}),
                ('softness',0,100,{'softness_size':6}),
                ('softness_size',.25,8,{'softness':100}),
                ('bloom_strength',0,100,{'bloom_threshold':30}),
                ('bloom_size',3,50,{'bloom_enabled':True,'bloom_strength':75,'bloom_threshold':30}),
                ('bloom_threshold',0,500,{'bloom_enabled':True,'bloom_strength':75}),
                ('vignette_strength',0,100,{}),
                ('vignette_radius',.1,.8,{'vignette_enabled':True,'vignette_strength':80,'vignette_feather':.3}),
                ('vignette_feather',.1,.8,{'vignette_enabled':True,'vignette_strength':80,'vignette_radius':.2}),
            ]:
                base(stock,**extra);spin(key,lo);settle()
                compare(key,lambda k=key,v=hi:spin(k,v))
            for group,keys in FILM_GROUPS.items():
                settings={keys[0]:500 if group in ('grain','halation','acutance') else 75,group+'_enabled':True}
                if group=='bloom':settings['bloom_threshold']=30
                base(stock,**settings)
                compare(group+' switch off',lambda g=group:w.film_checks[g+'_enabled'].setChecked(False))
                compare(group+' switch on',lambda g=group:w.film_checks[g+'_enabled'].setChecked(True))
            base(stock,grain=500,grain_size=2,grain_enabled=True)
            compare('grain seed',lambda:w.film_seed.setValue(w.film_seed.value()+19))
            # Editing a disabled effect should visibly enable it.
            base(stock,grain_enabled=False,grain=0)
            compare('grain size enables grain',lambda:spin('grain_size',3))
            assert w.film_checks['grain_enabled'].isChecked() and w.film_spins['grain'].value()==100
            base(stock,bloom_enabled=False)
            compare('bloom adjustment enables bloom',lambda:spin('bloom_threshold',0))
            base(stock,softness=0)
            compare('softness size enables softness',lambda:spin('softness_size',4))
            for i,value in enumerate([.7,.15,1.4,1.6,.7,-1,.8,.8,.3,8500,.3,1.5]):
                base(stock)
                compare(CONTROLS[i][0],lambda n=i,v=value:w.spins[n].setValue(v))
            print('PASS all film effects, switches, seed and 12 manual controls:',stock,flush=True)
        for i,value in enumerate([.7,.15,1.4,1.6,.7,-1,.8,.8,.3,8500,.3,1.5]):
            base('none');compare(CONTROLS[i][0],lambda n=i,v=value:w.spins[n].setValue(v))
        base('gold200');w.idle_timer.stop();ticks=[];w.grade_timer.timeout.connect(lambda:ticks.append(time.monotonic()))
        for value in range(30):w.spins[0].setValue(value/100);QTest.qWait(2)
        assert ticks,'Continuous edits postponed every preview update until the drag ended'
        settle();w.idle_timer.start();report['continuous_edits_update_before_release']=True
        base('gold200');w.before.setChecked(True);settle();assert 'BEFORE' in w.status.text()
        compare('editing exits Before view',lambda:spin('grain',800))
        assert not w.before.isChecked() and 'BEFORE' not in w.status.text()
        w.before.setChecked(True);settle();compare('stock selection exits Before view',lambda:w.film_stock.setCurrentIndex(2))
        assert not w.before.isChecked()
        # A selected but unloaded recording profile must not silently skip the film.
        w.profile.setCurrentIndex(1);w.load_preview();position=w.decoder.position
        w.profile.setCurrentIndex(4);w.film_stock.setCurrentIndex(1);settle()
        assert w.loaded_profile==4 and abs(w.decoder.position-position)<1/w.fps and w.films()['stock']=='gold200'
        before=image();w.load_preview();assert abs(w.decoder.position-position)<1/w.fps
        assert np.array_equal(before,image()),'Reload changed the current frame'
        # Older presets without size controls retain the supplied stock defaults.
        older=defaults('gold200')
        for key in ('grain_size','halation_size','softness_size'):older.pop(key)
        assert validate_film(older,4)==defaults('gold200')
        report.update(errors=errors,live_profile_reload=True,bypass_feedback=True,older_presets=True)
        (ROOT/'controls-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps({'passed_preview_changes':len(report['cases']),'errors':errors,'profile_reload_preserves_frame':True}),flush=True)
    finally:w.close()

if __name__=='__main__':main(sys.argv[1])
