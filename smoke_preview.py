"""Basic on-screen smoke test on the local DJI sample."""
import sys
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
from app import Window, inspect_video

source = sys.argv[1]
metadata, _ = inspect_video(source)
assert metadata['pix_fmt'] == 'yuv420p10le'
app = QApplication([])
window = Window()
window.show()
window.filename = source
window.fps = 59.94
window.profile.setCurrentIndex(1)
result = {'ok': False}

def start():
    window.load_preview()
    if window.decoder is None:
        print('Preview failed:', window.status.text(), flush=True)
        app.exit(1)
        return
    window.toggle_play()

def finish():
    frames = window.decoder.count if window.decoder else 0
    print('Frames presented:', frames, 'HDR:', window.decoder.hdr_active if window.decoder else False, flush=True)
    result['ok'] = frames > 30
    app.exit(0 if result['ok'] else 1)

QTimer.singleShot(500, start)
QTimer.singleShot(4000, finish)
sys.exit(app.exec())
