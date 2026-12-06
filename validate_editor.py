"""Exercise the actual UI with GPU playback, paused grading, seek and project load."""
import json
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from editor import Window
ROOT=Path(__file__).parent
app=QApplication([]);w=Window();w.show();errors=[];report={};source=sys.argv[1];seconds=float(sys.argv[2]) if len(sys.argv)>2 else 10
completed_frames=0;completed_drops=0
w.message=lambda e:errors.append(str(e))

def start():
    try:
        w.select_video(source);w.profile.setCurrentIndex(4);w.load_preview();assert w.decoder,errors
        timings=[]
        for i in range(10):
            w.spins[0].setValue(i*.05);t=time.perf_counter();w.apply_grade();timings.append((time.perf_counter()-t)*1000)
        report['paused_grade_ms_max']=max(timings);assert max(timings)<100,timings
        w.seek_to(60);assert abs(w.decoder.position-60/w.fps)<1/w.fps
        w.mark_in();w.seek_to(179);w.mark_out();assert w.in_frame==60 and w.out_frame==180
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'project.json';path.write_text(json.dumps(w.project()))
            w.spins[0].setValue(1)
            with patch('editor.QFileDialog.getOpenFileName',return_value=(str(path),'')):w.open_project()
        assert w.spins[0].value()==.45 and w.in_frame==60 and w.out_frame==180
        report['project_reopen']=True
        w.in_frame=0;w.out_frame=w.frames;w.seek_to(0);w.preview_quality.setCurrentIndex(2);w.toggle_play();report['clock']=time.perf_counter()
        loop_timer.start();QTimer.singleShot(round(seconds*1000),finish)
    except Exception as e:errors.append(repr(e));finish()

def finish():
    loop_timer.stop()
    if report.get('clock'):
        elapsed=time.perf_counter()-report.pop('clock');report['playback_duration_seconds']=elapsed;report['playback_display_fps']=(completed_frames+w.render_count)/elapsed;report['playback_source_seconds']=w.decoder.position;report['dropped_frames']=completed_drops+w.dropped;report['cpu_readbacks']=w.decoder.cpu_readbacks;report['hdr_active']=w.decoder.hdr_active
        assert w.decoder.cpu_readbacks==0
        if report['playback_display_fps']<w.fps*.99 or report['dropped_frames']:
            errors.append('Playback did not meet the 99% source-rate / zero skipped-frame baseline.')
        w.stop();w.quality_changed();w.redraw();w.grab().save(str(ROOT/'editor-ui.png'))
    report['errors']=errors;(ROOT/'editor-results.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True);w.close();app.exit(1 if errors else 0)

def loop_clip():
    global completed_frames,completed_drops
    if report.get('clock') and not w.playing:
        completed_frames+=w.render_count;completed_drops+=w.dropped;w.toggle_play()

loop_timer=QTimer();loop_timer.setInterval(20);loop_timer.timeout.connect(loop_clip)
QTimer.singleShot(300,start)
sys.exit(app.exec())
