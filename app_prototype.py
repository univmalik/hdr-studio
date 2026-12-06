"""HDR Studio's native HDR display and media inspection prototype."""
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
import gc

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication, QComboBox, QFileDialog, QHBoxLayout, QLabel, QMainWindow,
    QMessageBox, QPushButton, QVBoxLayout, QWidget,
)

import hdr_native
_ffmpeg_dlls = os.add_dll_directory(str(Path(__file__).parent / "ffmpeg-9.1-full_build-shared" / "bin"))
import gpu_decode


def inspect_video(path):
    """Inspect the first actual video stream; attached pictures are excluded."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    data = json.loads(result.stdout)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    if not video:
        raise ValueError("The selected file has no video stream.")
    return video, data.get("format", {})


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("HDR Studio — playback prototype")
        self.resize(1100, 760)
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        title = QLabel("HDR STUDIO  /  PLAYBACK TEST")
        title.setStyleSheet("font-size: 22px; font-weight: 700; color: #e5eaf0")
        layout.addWidget(title)
        subtitle = QLabel("Development preview · Silent video playback test · Grading and export are not implemented")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)
        self.surface = QWidget()
        self.surface.setAttribute(Qt.WidgetAttribute.WA_NativeWindow)
        self.surface.setMinimumSize(480, 270)
        layout.addWidget(self.surface, 1)
        self.status = QLabel("Initializing HDR display…")
        layout.addWidget(self.status)
        self.pattern_label = QLabel("Test pattern: 80 · 203 · 400 · 1000 nits  |  Ramp: 0–1000 nits")
        layout.addWidget(self.pattern_label)
        row = QHBoxLayout()
        open_button = QPushButton("Inspect video…")
        open_button.clicked.connect(self.open_video)
        row.addWidget(open_button)
        self.profile = QComboBox()
        self.profile.addItems(["Choose source profile…", "Rec.709", "Rec.2100 HLG", "Rec.2100 PQ", "Action 6 D-Log M (approximate HDR transform)"])
        self.profile.currentIndexChanged.connect(self.profile_changed)
        row.addWidget(self.profile, 1)
        self.load_button = QPushButton("Load preview")
        self.load_button.clicked.connect(self.load_preview)
        row.addWidget(self.load_button)
        self.play_button = QPushButton("Play")
        self.play_button.setEnabled(False)
        self.play_button.clicked.connect(self.toggle_play)
        row.addWidget(self.play_button)
        layout.addLayout(row)
        self.info = QLabel("No video selected. The test pattern is not a video preview.")
        self.info.setWordWrap(True)
        layout.addWidget(self.info)
        self.setStyleSheet("QWidget { background: #151a21; color: #c8d2df; font-size: 13px; } QPushButton, QComboBox { background: #2b3746; border: 1px solid #455769; border-radius: 5px; padding: 8px; }")
        self.preview = None
        self.decoder = None
        self.filename = None
        self.fps = 0
        self.playing = False
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.render)
        QTimer.singleShot(0, self.initialize_preview)

    def initialize_preview(self):
        try:
            self.preview = hdr_native.Preview(int(self.surface.winId()))
            self.render()
            self.timer.start(250)
        except Exception as exc:
            self.status.setText("HDR test surface unavailable: " + str(exc))

    def render(self):
        try:
            if self.decoder is not None:
                if self.playing and not self.decoder.next():
                    self.playing = False
                    self.play_button.setText("Play")
                    self.play_button.setEnabled(False)
                    self.status.setText("End of clip — use Load preview to restart")
                    self.timer.stop()
                    return
                self.decoder.present()
                active = self.decoder.hdr_active
            else:
                self.preview.render()
                active = self.preview.hdr_active
            self.status.setText("HDR active on preview monitor" if active else "HDR inactive — preview may clip; enable Windows HDR on this monitor")
        except Exception as exc:
            self.timer.stop()
            self.preview = None
            self.status.setText("Display device error: " + str(exc) + ". Restart to retry.")

    def open_video(self):
        filename, _ = QFileDialog.getOpenFileName(self, "Inspect video", "", "Video files (*.mp4 *.mov *.mkv *.m4v);;All files (*)")
        if not filename:
            return
        try:
            v, fmt = inspect_video(filename)
            if v.get('pix_fmt') not in ('yuv420p', 'yuv420p10le') or v.get('color_range') not in ('tv', 'mpeg'):
                raise ValueError("This experimental preview currently supports only limited-range 8-bit or 10-bit 4:2:0 video with explicit range metadata.")
            rate = v.get("avg_frame_rate", "0/1")
            fps = float(Fraction(rate)) if rate not in ("0/0", "N/A") else 0
            self.profile.setCurrentIndex(0)
            self.playing = False
            self.play_button.setText("Play")
            self.filename = filename
            self.fps = fps
            self.info.setText(f"{Path(filename).name}  ·  {v.get('width')} × {v.get('height')}  ·  {fps:.2f} fps  ·  {v.get('codec_name')} {v.get('profile', '')}  ·  {v.get('pix_fmt')}\n"
                              f"Metadata: primaries {v.get('color_primaries', 'unknown')}, transfer {v.get('color_transfer', 'unknown')}, matrix {v.get('color_space', 'unknown')}. Select the actual source profile.")
        except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Cannot inspect video", str(exc))

    def profile_changed(self):
        self.profile.setToolTip("DJI D-Log M conversion is not implemented in this prototype." if self.profile.currentIndex() == 4 else "Load preview again to apply a changed source profile.")

    def load_preview(self):
        if not self.filename:
            QMessageBox.information(self, "Choose video", "Inspect a video first.")
            return
        profile = self.profile.currentIndex()
        if profile not in (1, 2, 3):
            QMessageBox.information(self, "Choose source profile", "Select the confirmed Rec.709, HLG or PQ source profile. D-Log M playback is not implemented yet.")
            return
        self.timer.stop()
        self.playing = False
        self.play_button.setText("Play")
        self.play_button.setEnabled(False)
        self.decoder = None
        self.preview = None
        gc.collect()
        try:
            decoder = gpu_decode.Decoder(self.filename)
            decoder.attach(int(self.surface.winId()), profile)
            if not decoder.next():
                raise ValueError("No video frame could be decoded.")
            self.decoder = decoder
            self.decoder.present()
            self.pattern_label.setText("Experimental preview · silent playback · 203-nit Rec.709 white / nominal 1000-nit HLG")
            self.play_button.setEnabled(True)
            self.timer.start(max(1, round(1000 / (self.fps or 30))))
        except Exception as exc:
            self.status.setText("Video preview unavailable: " + str(exc))

    def toggle_play(self):
        self.playing = not self.playing
        self.play_button.setText("Pause" if self.playing else "Play")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = Window()
    window.show()
    sys.exit(app.exec())
