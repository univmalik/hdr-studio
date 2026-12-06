"""Exercise film controls, compatibility, and the actual film-enabled GUI export."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from editor import Window,ROOT,BIN
from film import defaults
from validate_film import hlg

app=QApplication([]);w=Window();w.show();errors=[];w.message=lambda e:errors.append(str(e))
folder=Path(tempfile.mkdtemp(prefix='film-gui-',dir=ROOT));report={'folder':str(folder)}
out=folder/'Ektar-HLG.mp4';began=time.monotonic();started=False;expected=None
benchmark=False;completed=0;skipped=0;play_clock=0

def read_json_into(method,data):
    path=folder/'settings.json';path.write_text(json.dumps(data),encoding='utf-8')
    with patch('editor.QFileDialog.getOpenFileName',return_value=(str(path),'')):method()

def start():
    global benchmark,play_clock
    try:
        w.select_video(sys.argv[1]);assert not w.film_stock.isEnabled()
        assert not w.film_profile_hint.isHidden() and not w.film_profile_button.isHidden()
        w.film_profile_button.click();assert w.decoder and w.film_stock.isEnabled(),errors
        assert w.film_profile_hint.isHidden() and w.film_profile_button.isHidden()
        w.spins[0].setValue(.4);w.film_stock.setCurrentIndex(1);assert w.films()==defaults('gold200') and w.spins[0].value()==.4
        w.film_treatment.setCurrentIndex(1);w.film_spins['halation'].setValue(165);w.film_checks['bloom_enabled'].setChecked(True)
        saved=w.films();w.apply_grade();w.film_stock.setCurrentIndex(2)
        assert w.films()==defaults('ektar100') and w.spins[0].value()==.4
        read_json_into(w.load_preset,{'version':2,'grade':w.grades(),'film':saved});assert w.films()==saved
        before=w.project();bad=dict(before,film=dict(saved,grain=float('inf')))
        read_json_into(w.open_project,bad);assert errors and w.project()==before;errors.clear()
        w.in_frame=60;w.out_frame=90;project=w.project();w.film_stock.setCurrentIndex(2)
        read_json_into(w.open_project,project);assert w.films()==saved and w.in_frame==60 and w.out_frame==90,errors
        old=dict(project,version=1);old.pop('film');read_json_into(w.open_project,old)
        assert w.films()['stock']=='none'
        w.film_stock.setCurrentIndex(1);w.film_treatment.setCurrentIndex(1);w.reset_film();assert w.films()==defaults('gold200')
        w.reset_grade();assert w.films()==defaults('gold200') and w.spins[0].value()==0
        w.profile.setCurrentIndex(1);assert w.films()['stock']=='none' and not w.film_stock.isEnabled()
        w.profile.setCurrentIndex(4);w.film_stock.setCurrentIndex(1);w.load_preview();w.apply_grade()
        app.processEvents();w.grab().save(str(ROOT/'film-editor-ui.png'))
        report['controls_and_compatibility']=True
        w.film_stock.setCurrentIndex(2);w.load_preview();w.in_frame=0;w.out_frame=w.frames;w.seek_to(0)
        benchmark=True;play_clock=time.perf_counter();w.toggle_play();QTimer.singleShot(10000,begin_export)
    except BaseException as e:
        errors.append(repr(e));finish()

def begin_export():
    global benchmark,started,expected
    try:
        benchmark=False;elapsed=time.perf_counter()-play_clock
        report['film_preview']=dict(fps=(completed+w.render_count)/elapsed,dropped_frames=skipped+w.total_dropped,scale=w.scale,cpu_readbacks=w.decoder.cpu_readbacks)
        assert w.decoder.cpu_readbacks==0
        w.stop();w.seek_to(60)
        w.set_preview_zoom(4);w.pan_preview(30,10);report['export_from_zoomed_preview']=True
        shape=(w.metadata['height'],w.metadata['width'],4)
        nits=np.frombuffer(w.decoder.read_master(),np.float16).reshape(shape)[...,:3].astype(np.float32)
        expected=np.round(64+876*(hlg(nits)@np.array([.2627,.678,.0593])))
        w.in_frame=60;w.out_frame=90;w.start_export(str(out));started=True
    except BaseException as e:
        errors.append(repr(e));finish()

def finish():
    report['errors']=errors;(ROOT/'film-editor-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True);timer.stop();w.close();app.exit(1 if errors else 0)

def poll():
    global completed,skipped
    if benchmark and not w.playing:
        completed+=w.render_count;skipped+=w.total_dropped;w.toggle_play()
    if started and w.process is None:
        try:
            assert out.exists() and not errors,(w.export_result,errors)
            raw=subprocess.check_output([str(BIN/'ffmpeg.exe'),'-v','error','-i',str(out),'-frames:v','1','-pix_fmt','yuv420p10le','-f','rawvideo','pipe:1'],creationflags=subprocess.CREATE_NO_WINDOW)
            h,wi=expected.shape;actual=np.frombuffer(raw,dtype='<u2')[:h*wi].reshape(h,wi)
            error=float(np.abs(actual-expected).mean());assert error<5,error
            report.update(gui_film_export=True,luma_mean_code_error=error,result=w.export_result)
        except BaseException as e:errors.append(repr(e))
        finish()
    elif time.monotonic()-began>180:
        errors.append('Film GUI validation timed out.');w.cancel_export();finish()

timer=QTimer();timer.timeout.connect(poll);timer.start(100);QTimer.singleShot(300,start)
sys.exit(app.exec())
