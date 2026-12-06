import json
from pathlib import Path
import sys
import tempfile
import time
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from editor import Window
ROOT=Path(__file__).parent
app=QApplication([]);w=Window();w.show();errors=[];w.message=lambda e:errors.append(str(e));folder=Path(tempfile.mkdtemp(prefix='gui-export-',dir=ROOT));out=folder/'test-HLG.mp4';clock=time.monotonic();started=False
def start():
    global started
    try:
        w.select_video(sys.argv[1]);w.profile.setCurrentIndex(4);w.load_preview();assert w.decoder,errors
        w.in_frame=60;w.out_frame=90;w.trim_text();w.start_export(str(out));started=True
    except Exception as e:errors.append(str(e));app.exit(1)
def poll():
    if started and w.process is None:
        assert out.exists() and not errors,(w.export_result,errors)
        rect=w.frameGeometry();w.screen().grabWindow(0,rect.x(),rect.y(),rect.width(),rect.height()).save(str(ROOT/'editor-screen.png'))
        print(json.dumps({'gui_export':True,'result':w.export_result,'errors':errors}),flush=True);timer.stop();w.close();app.exit(0)
    elif time.monotonic()-clock>90:
        print('Timed out',errors,flush=True);w.cancel_export();app.exit(1)
timer=QTimer();timer.timeout.connect(poll);timer.start(100);QTimer.singleShot(300,start);sys.exit(app.exec())
