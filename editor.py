"""Local HDR grading editor. Video processing runs in the native NVIDIA engine."""
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from fractions import Fraction

from PySide6.QtCore import Qt,QTimer,QProcess
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QPushButton,QComboBox,QSlider,QDoubleSpinBox,QSpinBox,QFileDialog,QMessageBox,QScrollArea,QFormLayout,QCheckBox,QProgressBar)
ROOT=Path(__file__).parent
BIN=ROOT/'ffmpeg-9.1-full_build-shared'/'bin'
_dll=os.add_dll_directory(str(BIN))
from engine_loader import hdr_engine
from colour import configure,GRADE_DEFAULTS
from film import defaults as film_defaults,validate_film,set_film,EFFECTS,STOCKS
from preview_view import PreviewView

CONTROLS=[('Exposure',-5,5,.01),('Brightness',-1,1,.01),('Contrast',.2,2.5,.01),('Saturation',0,2,.01),('Vibrance',-1,1,.01),('Highlights',-2,2,.01),('Shadows',-2,2,.01),('Whites',-2,2,.01),('Blacks',-1,1,.01),('Temperature',2000,12000,100),('Tint',-1,1,.01),('Sharpness',0,2,.01)]
FILM_GROUPS={'halation':('halation','halation_size'),'grain':('grain','grain_size','seed'),
             'acutance':('acutance',),'bloom':('bloom_strength','bloom_size','bloom_threshold'),
             'vignette':('vignette_strength','vignette_radius','vignette_feather')}

def inspect_video(path):
    p=subprocess.run([str(BIN/'ffprobe.exe'),'-v','error','-show_streams','-show_format','-of','json',str(path)],capture_output=True,text=True,check=True,creationflags=subprocess.CREATE_NO_WINDOW)
    data=json.loads(p.stdout)
    v=next((s for s in data.get('streams',[]) if s.get('codec_type')=='video' and not s.get('disposition',{}).get('attached_pic')),None)
    if not v: raise ValueError('No video stream found.')
    if v.get('pix_fmt') not in ('yuv420p','yuv420p10le') or v.get('color_range')!='tv': raise ValueError('This version supports limited-range 8/10-bit 4:2:0 footage.')
    rate=Fraction(v['avg_frame_rate'])
    if rate<=0 or rate!=Fraction(v['r_frame_rate']): raise ValueError('This version requires constant-frame-rate footage.')
    return v,data.get('format',{})

def validate_grade(values):
    if not isinstance(values,list) or len(values)!=12: raise ValueError('Invalid grading settings.')
    result=[float(x) for x in values]
    for x,(_,lo,hi,_) in zip(result,CONTROLS):
        if not math.isfinite(x) or not lo<=x<=hi: raise ValueError('A grading value is outside its supported range.')
    return result

class PreviewSurface(QWidget):
    def __init__(self,editor):
        super().__init__();self.editor=editor;self.drag_position=None
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip('Pause to inspect. Scroll to zoom, drag to pan, double-click to Fit. Keys: + / - zoom, 0 Fit, 1 native pixels.')

    def refresh_cursor(self):
        cursor=Qt.CursorShape.ClosedHandCursor if self.drag_position is not None else Qt.CursorShape.OpenHandCursor if self.editor.can_pan_preview() else Qt.CursorShape.ArrowCursor
        self.setCursor(cursor)

    def cancel_drag(self):
        self.drag_position=None
        if QWidget.mouseGrabber() is self:self.releaseMouse()
        self.refresh_cursor()

    def wheelEvent(self,event):
        if not self.editor.can_navigate_preview():event.ignore();return
        delta=event.angleDelta().y() or event.pixelDelta().y()
        if not delta:event.ignore();return
        factor=1.25**max(-8,min(8,delta/120))
        self.editor.zoom_preview(factor,(event.position().x(),event.position().y()));event.accept()

    def mousePressEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.editor.can_pan_preview():
            self.drag_position=event.position();self.setFocus(Qt.FocusReason.MouseFocusReason);self.refresh_cursor();event.accept()
        else:super().mousePressEvent(event)

    def mouseMoveEvent(self,event):
        if self.drag_position is not None and self.editor.can_navigate_preview():
            delta=event.position()-self.drag_position;self.drag_position=event.position()
            self.editor.pan_preview(delta.x(),delta.y());event.accept()
        else:super().mouseMoveEvent(event)

    def mouseReleaseEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.drag_position is not None:
            self.cancel_drag();event.accept()
        else:super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self,event):
        if event.button()==Qt.MouseButton.LeftButton and self.editor.can_navigate_preview():
            self.cancel_drag();self.editor.reset_preview_view();event.accept()
        else:super().mouseDoubleClickEvent(event)

    def keyPressEvent(self,event):
        if self.editor.can_navigate_preview():
            action={Qt.Key.Key_Plus:lambda:self.editor.zoom_preview(1.25),Qt.Key.Key_Equal:lambda:self.editor.zoom_preview(1.25),Qt.Key.Key_Minus:lambda:self.editor.zoom_preview(.8),Qt.Key.Key_0:self.editor.reset_preview_view,Qt.Key.Key_1:self.editor.native_preview_view}.get(event.key())
            if action:action();event.accept();return
        super().keyPressEvent(event)

    def resizeEvent(self,event):
        super().resizeEvent(event)
        if hasattr(self.editor,'zoom_widgets'):QTimer.singleShot(0,self.editor.preview_resized)

class Window(QMainWindow):
    def __init__(self):
        super().__init__();self.setWindowTitle('HDR Studio — NVIDIA HLG editor');self.resize(1280,860)
        self.decoder=None;self.filename=None;self.metadata={};self.fps=0;self.frames=0;self.playing=False;self.loaded_profile=0
        self.in_frame=0;self.out_frame=0;self.process=None;self.jobdir=None;self.export_result=None;self.close_pending=False
        self.transport_buttons=[];self._applied_film=None;self.view=PreviewView()
        self.scale=1;self.render_count=0;self.dropped=0;self.total_dropped=0;self.perf_clock=time.perf_counter();self.last_display=0;self.last_ui=0
        root=QWidget();self.setCentralWidget(root);outer=QVBoxLayout(root)
        top=QHBoxLayout();title=QLabel('HDR STUDIO');title.setStyleSheet('font-size:24px;font-weight:700;color:#f2f5f8');top.addWidget(title);top.addStretch();top.addWidget(QLabel('Rec.2100 HLG · 10-bit HEVC · NVIDIA'));outer.addLayout(top)
        self.source_row=QWidget();source=QHBoxLayout(self.source_row);source.setContentsMargins(0,0,0,0)
        self.open_button=QPushButton('Open video…');self.open_button.clicked.connect(self.open_video);source.addWidget(self.open_button)
        self.profile=QComboBox();self.profile.addItems(['Choose recording profile…','Rec.709','Rec.2100 HLG','Rec.2100 PQ','Action 6 D-Log M — approximate HDR transform']);self.profile.currentIndexChanged.connect(self.profile_changed);source.addWidget(self.profile,1)
        self.load_button=QPushButton('Load preview');self.load_button.clicked.connect(self.load_preview);source.addWidget(self.load_button);outer.addWidget(self.source_row)
        body=QHBoxLayout();left=QVBoxLayout();self.surface=PreviewSurface(self);self.surface.setAttribute(Qt.WidgetAttribute.WA_NativeWindow);self.surface.setMinimumSize(360,180);self.surface.setStyleSheet('background:black');left.addWidget(self.surface,1)
        self.status=QLabel('Open a clip and select its recording profile.');self.status.setWordWrap(True);left.addWidget(self.status)
        self.disclosure=QLabel('Silent preview · Export retains source audio · HLG master: 1000 nits / reference white: 203 nits');self.disclosure.setWordWrap(True);left.addWidget(self.disclosure)
        self.timeline=QSlider(Qt.Orientation.Horizontal);self.timeline.setEnabled(False);self.timeline.sliderReleased.connect(self.seek_slider);left.addWidget(self.timeline)
        transport=QHBoxLayout()
        for text,slot in [('◀ Frame',lambda:self.step(-1)),('Play',self.toggle_play),('Frame ▶',lambda:self.step(1)),('Mark in',self.mark_in),('Mark out',self.mark_out)]:
            b=QPushButton(text);b.clicked.connect(slot);transport.addWidget(b);self.transport_buttons.append(b)
            if text=='Play': self.play_button=b
        self.play_button.setEnabled(False);left.addLayout(transport)
        tools=QHBoxLayout();self.before=QCheckBox('Before grade');self.before.setToolTip('Bypass all grading and film effects. Changing a grade or film setting returns to the edited view.');self.before.toggled.connect(self.before_changed);tools.addWidget(self.before);self.preview_quality=QComboBox();self.preview_quality.addItems(['Auto preview','Full','Half','Quarter']);self.preview_quality.currentIndexChanged.connect(self.quality_changed);tools.addWidget(self.preview_quality);self.time_label=QLabel('00:00 / 00:00');tools.addWidget(self.time_label);left.addLayout(tools)
        viewtools=QHBoxLayout();viewtools.addWidget(QLabel('Still view'))
        self.zoom_out=QPushButton('−');self.zoom_out.setMaximumWidth(32);self.zoom_out.clicked.connect(lambda:self.zoom_preview(.8));viewtools.addWidget(self.zoom_out)
        self.zoom_spin=QDoubleSpinBox();self.zoom_spin.setRange(.05,64);self.zoom_spin.setDecimals(2);self.zoom_spin.setSingleStep(.25);self.zoom_spin.setSuffix('×');self.zoom_spin.setValue(1);self.zoom_spin.setToolTip('Zoom relative to Fit. Use 1:1 for one source pixel per display pixel.');self.zoom_spin.valueChanged.connect(self.set_preview_zoom);viewtools.addWidget(self.zoom_spin)
        self.zoom_in=QPushButton('+');self.zoom_in.setMaximumWidth(32);self.zoom_in.clicked.connect(lambda:self.zoom_preview(1.25));viewtools.addWidget(self.zoom_in)
        self.fit_button=QPushButton('Fit');self.fit_button.clicked.connect(self.reset_preview_view);viewtools.addWidget(self.fit_button)
        self.native_view_button=QPushButton('1:1');self.native_view_button.clicked.connect(self.native_preview_view);viewtools.addWidget(self.native_view_button)
        viewhint=QLabel('Pause · Scroll to zoom · Drag to pan');viewhint.setWordWrap(True);viewtools.addWidget(viewhint,1);left.addLayout(viewtools)
        self.zoom_widgets=[self.zoom_out,self.zoom_spin,self.zoom_in,self.fit_button,self.native_view_button]
        for widget in self.zoom_widgets:widget.setEnabled(False)
        self.trim_label=QLabel('Trim: full clip');left.addWidget(self.trim_label);body.addLayout(left,1)
        panel=QWidget();panel.setMinimumWidth(300);panel.setMaximumWidth(360);controls=QVBoxLayout(panel);controls.addWidget(QLabel('Film stock  -  Action 6 D-Log M'))
        self.film_stock=QComboBox();self.film_stock.addItems(['None','Gold 200','Ektar 100']);self.film_stock.setEnabled(False);controls.addWidget(self.film_stock)
        self.film_stock.setToolTip('Choose Action 6 D-Log M as the recording profile to enable the film stocks.')
        self.film_help=QLabel('100% / 1× = stock defaults. Raise strength and size for a stronger look; use 1:1 to inspect grain.');self.film_help.setWordWrap(True);controls.addWidget(self.film_help)
        self.film_profile_hint=QLabel('For footage recorded in Action 6 D-Log M, select that recording profile to enable Gold 200 and Ektar 100.');self.film_profile_hint.setWordWrap(True);controls.addWidget(self.film_profile_hint)
        self.film_profile_button=QPushButton('Use Action 6 D-Log M profile');self.film_profile_button.setToolTip('Select this recording profile and load the preview when a video is open.');self.film_profile_button.clicked.connect(self.enable_film_profile);controls.addWidget(self.film_profile_button)
        scroll=QScrollArea();scroll.setWidgetResizable(True);formwidget=QWidget();form=QFormLayout(formwidget);self.spins=[]
        self.film_box=QWidget();filmform=QFormLayout(self.film_box);filmform.setContentsMargins(0,0,0,0);filmform.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapAllRows)
        self.film_treatment=QComboBox();self.film_treatment.addItems(['Balanced V2','Shadow-open V3']);filmform.addRow('Gold treatment',self.film_treatment)
        self.film_spins={};self.film_checks={};self.film_sliders={}
        names={'halation':'Halation %','halation_size':'Halation size ×','grain':'Grain %','grain_size':'Grain size ×','softness':'Film softness %','softness_size':'Softness size ×','acutance':'Acutance %','bloom_strength':'Bloom %','bloom_size':'Bloom size (4K px)','bloom_threshold':'Bloom threshold (nits)','vignette_strength':'Vignette %','vignette_radius':'Vignette radius','vignette_feather':'Vignette feather'}
        for key in EFFECTS:
            lo,hi=EFFECTS[key];row=QWidget();line=QHBoxLayout(row);line.setContentsMargins(0,0,0,0)
            switch={'halation':'halation_enabled','grain':'grain_enabled','acutance':'acutance_enabled','bloom_strength':'bloom_enabled','vignette_strength':'vignette_enabled'}.get(key)
            if switch:
                check=QCheckBox('On');self.film_checks[switch]=check;line.addWidget(check);check.toggled.connect(lambda on,k=switch:self.film_effect_toggled(k,on))
            spin=QDoubleSpinBox();spin.setMaximumWidth(100);spin.setRange(lo,hi);small=hi<=8;spin.setDecimals(2 if small else 1);spin.setSingleStep(.05 if small else 1);self.film_spins[key]=spin
            if key in ('halation','grain','acutance'):spin.setToolTip('100% is the stock default. Up to 1000% is available for a stronger creative effect. Adjusting the amount turns the effect on.')
            if key=='acutance':spin.setToolTip('Film edge contrast in the negative. 100% is the stock default; Sharpness is a separate manual adjustment.')
            if key in ('halation','grain','softness','acutance','bloom_strength','vignette_strength'):
                slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(0,int(hi*10));self.film_sliders[key]=slider;line.addWidget(slider,1)
                slider.valueChanged.connect(lambda v,s=spin:s.setValue(v/10))
                spin.valueChanged.connect(lambda v,s=slider:self.sync_slider(s,round(v*10)))
            line.addWidget(spin);spin.valueChanged.connect(lambda value,k=key:self.film_effect_changed(k,value));filmform.addRow(names[key],row)
        self.film_seed=QSpinBox();self.film_seed.setRange(0,2147483647);self.film_seed.valueChanged.connect(lambda value:self.film_effect_changed('seed',value));filmform.addRow('Grain seed',self.film_seed)
        resetfilm=QPushButton('Reset film');resetfilm.clicked.connect(self.reset_film);filmform.addRow(resetfilm)
        form.addRow(self.film_box);form.addRow(QLabel('Manual colour grading'))
        self.film_stock.currentIndexChanged.connect(self.film_stock_changed);self.film_treatment.currentIndexChanged.connect(self.grade_changed)
        self.set_film_settings(film_defaults())
        for i,(name,lo,hi,step) in enumerate(CONTROLS):
            row=QWidget();line=QHBoxLayout(row);line.setContentsMargins(0,0,0,0);slider=QSlider(Qt.Orientation.Horizontal);slider.setRange(0,1000);spin=QDoubleSpinBox();spin.setDecimals(0 if i==9 else 2);spin.setRange(lo,hi);spin.setSingleStep(step);spin.setValue(GRADE_DEFAULTS[i]);slider.setValue(round((GRADE_DEFAULTS[i]-lo)/(hi-lo)*1000));line.addWidget(slider,1);line.addWidget(spin);self.spins.append(spin)
            slider.valueChanged.connect(lambda v,s=spin,a=lo,b=hi:s.setValue(a+(b-a)*v/1000))
            spin.valueChanged.connect(lambda v,s=slider,a=lo,b=hi:self.sync_slider(s,round((v-a)/(b-a)*1000)))
            spin.valueChanged.connect(self.grade_changed);form.addRow(name,row)
        scroll.setWidget(formwidget);controls.addWidget(scroll,1)
        for text,slot in [('Reset grade',self.reset_grade),('Save preset…',self.save_preset),('Load preset…',self.load_preset),('Save project…',self.save_project),('Open project…',self.open_project)]:
            b=QPushButton(text);b.clicked.connect(slot);controls.addWidget(b)
        body.addWidget(panel);outer.addLayout(body,1);self.panel=panel
        export=QHBoxLayout();export.addWidget(QLabel('HLG export'));self.mode=QComboBox();self.mode.addItems(['Target bitrate (Mbps)','Constant quality (CQ)']);export.addWidget(self.mode);self.bitrate=QSpinBox();self.bitrate.setRange(1,2000);self.bitrate.setValue(75);export.addWidget(self.bitrate);self.cq=QSpinBox();self.cq.setRange(1,51);self.cq.setValue(20);self.cq.hide();self.mode.currentIndexChanged.connect(lambda i:(self.bitrate.setVisible(i==0),self.cq.setVisible(i==1)));export.addWidget(self.cq)
        self.export_button=QPushButton('Export HLG…');self.export_button.clicked.connect(self.export_video);self.export_button.setEnabled(False);export.addWidget(self.export_button);self.cancel_button=QPushButton('Cancel export');self.cancel_button.clicked.connect(self.cancel_export);self.cancel_button.setEnabled(False);export.addWidget(self.cancel_button);outer.addLayout(export)
        self.progress=QProgressBar();self.progress.setRange(0,100);outer.addWidget(self.progress);self.export_status=QLabel('');self.export_status.setWordWrap(True);outer.addWidget(self.export_status);self.info=QLabel('No file loaded');self.info.setWordWrap(True);outer.addWidget(self.info)
        self.setStyleSheet('QWidget{background:#151a21;color:#c8d2df;font-size:12px;} QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{background:#293747;border:1px solid #455769;border-radius:4px;padding:4px;} QPushButton:disabled{color:#66717e;} QSlider::groove:horizontal{height:4px;background:#405064;} QSlider::handle:horizontal{width:12px;margin:-5px 0;background:#63bbda;border-radius:5px;} QProgressBar{text-align:center;} QProgressBar::chunk{background:#287a8e;}')
        self.timer=QTimer(self);self.timer.setTimerType(Qt.TimerType.PreciseTimer);self.timer.setInterval(3);self.timer.timeout.connect(self.tick)
        self.grade_timer=QTimer(self);self.grade_timer.setSingleShot(True);self.grade_timer.setInterval(16);self.grade_timer.timeout.connect(self.apply_grade)
        self.idle_timer=QTimer(self);self.idle_timer.setInterval(500);self.idle_timer.timeout.connect(self.idle_render);self.idle_timer.start()
        available=self.screen().availableGeometry();self.resize(min(1280,available.width()-40),min(860,available.height()-70))

    @staticmethod
    def sync_slider(slider,value):
        old=slider.blockSignals(True);slider.setValue(value);slider.blockSignals(old)
    def grades(self): return [s.value() for s in self.spins]
    def can_navigate_preview(self):return self.decoder is not None and not self.playing and self.process is None and self.loaded_profile==self.profile.currentIndex()
    def preview_geometry(self):return self.surface.width(),self.surface.height(),self.metadata.get('width',1),self.metadata.get('height',1)
    def can_pan_preview(self):
        if not self.can_navigate_preview():return False
        width,height,sw,sh=self.preview_geometry();iw,ih=self.view.size(width,height,sw,sh)
        return iw>width+.01 or ih>height+.01
    def refresh_preview_navigation(self):
        enabled=self.can_navigate_preview()
        for widget in self.zoom_widgets:widget.setEnabled(enabled)
        old=self.zoom_spin.blockSignals(True);self.zoom_spin.setValue(self.view.zoom);self.zoom_spin.blockSignals(old)
        if not enabled:self.surface.cancel_drag()
        else:self.surface.refresh_cursor()
    def apply_preview_view(self):
        self.view.clamp(*self.preview_geometry());self.refresh_preview_navigation()
        if self.decoder:self.decoder.set_view(self.view.zoom,self.view.x,self.view.y,self.view.native_pixels) if self.can_navigate_preview() else self.decoder.set_view(1,.5,.5)
    def set_preview_zoom(self,value,anchor=None):
        if not self.can_navigate_preview():return
        self.view.set_zoom(value,*self.preview_geometry(),anchor=anchor);self.quality_changed();self.redraw()
    def zoom_preview(self,factor,anchor=None):self.set_preview_zoom(self.view.zoom*factor,anchor)
    def pan_preview(self,dx,dy):
        if not self.can_navigate_preview():return
        self.view.pan(dx,dy,*self.preview_geometry());self.redraw()
    def reset_preview_view(self):
        self.view.reset();self.refresh_preview_navigation()
        if self.decoder:self.quality_changed();self.redraw()
    def native_preview_view(self):
        if not self.can_navigate_preview():return
        self.view.native_pixels=True;self.quality_changed();self.redraw()
    def preview_resized(self):
        if self.decoder and self.process is None:self.redraw()
    def films(self):
        result=film_defaults(STOCKS[self.film_stock.currentIndex()])
        result.update({k:s.value() for k,s in self.film_spins.items()})
        result.update({k:s.isChecked() for k,s in self.film_checks.items()})
        result['seed']=self.film_seed.value()
        result['treatment']='shadow_open' if result['stock']=='gold200' and self.film_treatment.currentIndex() else 'balanced'
        return validate_film(result,self.profile.currentIndex())
    def set_film_settings(self,value):
        f=validate_film(value);widgets=[self.film_stock,self.film_treatment,self.film_seed,*self.film_spins.values(),*self.film_checks.values()]
        previous=[w.blockSignals(True) for w in widgets]
        try:
            self.film_stock.setCurrentIndex(STOCKS.index(f['stock']));self.film_treatment.setCurrentIndex(int(f['treatment']=='shadow_open'))
            for k,s in self.film_spins.items():s.setValue(f[k])
            for k,s in self.film_checks.items():s.setChecked(f[k])
            for k,s in self.film_checks.items():s.setText('On' if f[k] else 'Off')
            self.film_seed.setValue(f['seed']);self.film_box.setEnabled(f['stock']!='none');self.film_box.setVisible(f['stock']!='none');self.film_treatment.setEnabled(f['stock']=='gold200')
        finally:
            for w,old in zip(widgets,previous):w.blockSignals(old)
        # Keep slider synchronization separate from user edits and auto-enable logic.
        for key,slider in self.film_sliders.items():self.sync_slider(slider,round(f[key]*10))
        self.grade_changed()
    def film_effect_changed(self,key,value):
        if key=='softness_size' and self.film_spins['softness'].value()==0:self.film_spins['softness'].setValue(film_defaults(STOCKS[self.film_stock.currentIndex()])['softness'])
        for group,keys in FILM_GROUPS.items():
            if key not in keys:continue
            primary=keys[0];check=self.film_checks[group+'_enabled'];on=value>0 if key==primary else True
            old=check.blockSignals(True);check.setChecked(on);check.setText('On' if on else 'Off');check.blockSignals(old)
            if on and key!=primary and self.film_spins[primary].value()==0:self.film_spins[primary].setValue(film_defaults(STOCKS[self.film_stock.currentIndex()])[primary])
            break
        self.grade_changed()
    def film_effect_toggled(self,key,on):
        self.film_checks[key].setText('On' if on else 'Off')
        primary=FILM_GROUPS[key.removesuffix('_enabled')][0]
        if on and self.film_spins[primary].value()==0:self.film_spins[primary].setValue(film_defaults(STOCKS[self.film_stock.currentIndex()])[primary])
        self.grade_changed()
    def film_stock_changed(self):
        self.set_film_settings(film_defaults(STOCKS[self.film_stock.currentIndex()]))
        if self.filename and self.profile.currentIndex()==4 and self.loaded_profile!=4:self.load_preview()
        elif self.decoder:self.grade_timer.stop();self.apply_grade()
    def reset_film(self):self.film_stock_changed()
    def enable_film_profile(self):
        self.profile.setCurrentIndex(4)
        if self.filename:self.load_preview()
    def message(self,error): QMessageBox.critical(self,'HDR Studio',str(error))
    def open_video(self):
        path,_=QFileDialog.getOpenFileName(self,'Open video','','Videos (*.mp4 *.mov *.mkv *.m4v);;All files (*)')
        if path:
            try:self.select_video(path)
            except Exception as e:self.message(e)
    def select_video(self,path):
        v,fmt=inspect_video(path);self.stop();self.decoder=None;gc.collect();self.filename=str(Path(path).resolve());self.metadata=v;self.fps=float(Fraction(v['avg_frame_rate']));self.frames=int(v.get('nb_frames') or round(float(v.get('duration',fmt['duration']))*self.fps));self.in_frame=0;self.out_frame=self.frames;self.profile.setCurrentIndex(0);self.loaded_profile=0;self.export_button.setEnabled(False);self.play_button.setEnabled(False);self.timeline.setEnabled(False);self.info.setText(f"{Path(path).name} · {v['width']} × {v['height']} · {self.fps:.3f} fps · {v['pix_fmt']} · Metadata transfer: {v.get('color_transfer','unknown')}");self.trim_text();self.status.setText('Confirm the recording profile, then load the preview.')
        self.reset_preview_view()
    def profile_changed(self):
        if hasattr(self,'film_stock'):
            enabled=self.profile.currentIndex()==4
            self.film_stock.setEnabled(enabled);self.film_profile_hint.setVisible(not enabled);self.film_profile_button.setVisible(not enabled)
            if self.profile.currentIndex()!=4:self.set_film_settings(film_defaults())
        if self.profile.currentIndex()!=self.loaded_profile:
            self.stop();self.play_button.setEnabled(False);self.export_button.setEnabled(False);self.status.setText('Load preview to apply the selected recording profile.')
        self.disclosure.setText(('Approximate Action 6 camera transform · LUT-derived with artistic highlight expansion · ' if self.profile.currentIndex()==4 else '')+'Silent preview · Source audio retained on export · 1000-nit HLG master')
    def load_preview(self,*_):
        if not self.filename or self.profile.currentIndex()==0:
            QMessageBox.information(self,'Select input','Open a video and confirm its recording profile first.');return
        position=self.decoder.position if self.decoder else 0
        self.stop();self.decoder=None;gc.collect()
        try:
            d=hdr_engine.Decoder(self.filename);configure(d,self.profile.currentIndex(),self.grades(),self.films());self._applied_film=self.films();d.attach(int(self.surface.winId()));
            d.set_bypass(self.before.isChecked())
            if not (d.seek(position) if position>0 else d.next()):raise ValueError('No frame decoded.')
            self.decoder=d;self.loaded_profile=self.profile.currentIndex();self.timeline.setRange(0,self.frames-1);self.timeline.setEnabled(True);self.play_button.setEnabled(True);self.export_button.setEnabled(True);self.quality_changed();self.redraw()
        except Exception as e:self.decoder=None;self.message(e)
    def redraw(self):
        if not self.decoder:return
        self.apply_preview_view();self.decoder.present();self.last_display=time.perf_counter()
        if self.can_navigate_preview() and self.view.native_pixels:
            self.view.zoom,self.view.x,self.view.y=self.decoder.view;self.refresh_preview_navigation()
        if self.playing and self.last_display-self.last_ui<.2:return
        look='BEFORE — all grading and film effects bypassed' if self.before.isChecked() else self.film_stock.currentText()+(' · Shadow-open' if self.film_stock.currentIndex()==1 and self.film_treatment.currentIndex() else '')
        self.last_ui=self.last_display;self.status.setText(('HDR active' if self.decoder.hdr_active else 'SDR tone-mapped preview')+f' · {look} · Preview 1/{self.scale} · {self.render_count} frames displayed');self.timeline.blockSignals(True)
        if not self.timeline.isSliderDown():self.timeline.setValue(round(self.decoder.position*self.fps))
        self.timeline.blockSignals(False);self.time_label.setText(f'{self.decoder.position:.2f}s / {self.frames/self.fps:.2f}s')
    def stop(self):
        self.playing=False;self.timer.stop();self.play_button.setText('Play');self.refresh_preview_navigation()
    def toggle_play(self):
        if not self.decoder or self.loaded_profile!=self.profile.currentIndex():return
        if self.playing:self.stop();self.quality_changed();self.redraw();return
        if self.decoder.position>=(self.out_frame-1)/self.fps:self.decoder.seek(self.in_frame/self.fps)
        if self.decoder.position<self.in_frame/self.fps:self.decoder.seek(self.in_frame/self.fps)
        self.playing=True;self.origin=self.decoder.position;self.clock=time.perf_counter();self.render_count=0;self.dropped=0;self.total_dropped=0;self.perf_clock=self.clock;self.play_button.setText('Pause');self.quality_changed();self.apply_preview_view();self.timer.start()
    def tick(self):
        if not self.decoder or not self.playing:return
        try:
            target=self.origin+time.perf_counter()-self.clock
            if target-self.decoder.position<1/self.fps:return
            skipped=0
            # Catch up minor timer jitter by presenting the next frame promptly.
            # Only skip decoded frames when playback is substantially behind.
            catchup=target-self.decoder.position>.1
            while target-self.decoder.position>=1/self.fps and skipped<(8 if catchup else 1):
                if self.decoder.position>=(self.out_frame-1)/self.fps or not self.decoder.next():self.stop();self.quality_changed();return
                skipped+=1
            self.dropped+=max(0,skipped-1);self.total_dropped+=max(0,skipped-1);self.redraw();self.render_count+=1
            if self.preview_quality.currentIndex()==0 and self.dropped>=8 and self.scale<4:
                self.scale*=2;self.decoder.set_scale(self.scale);self.dropped=0
        except Exception as e:self.stop();self.status.setText(str(e))
    def idle_render(self):
        if self.decoder and not self.playing and self.process is None:
            try:self.redraw()
            except Exception as e:self.status.setText(str(e))
    def quality_changed(self):
        index=self.preview_quality.currentIndex();self.scale=([1,1,2,4][index] if self.playing or index else 1)
        if not self.playing and (self.view.native_pixels or abs(self.view.zoom-1)>1e-6 or abs(self.view.x-.5)>1e-6 or abs(self.view.y-.5)>1e-6):self.scale=1
        if self.decoder:self.decoder.set_scale(self.scale)
    def grade_changed(self,*_):
        if hasattr(self,'before') and self.before.isChecked():
            old=self.before.blockSignals(True);self.before.setChecked(False);self.before.blockSignals(old)
        self.before_changed()
    def before_changed(self,*_):
        # Throttle updates: continuous dragging must not keep postponing the render.
        if hasattr(self,'grade_timer') and not self.grade_timer.isActive():self.grade_timer.start()
    def apply_grade(self):
        if not self.decoder or self.loaded_profile!=self.profile.currentIndex():return
        try:
            f=self.films()
            if f!=self._applied_film:set_film(self.decoder,f,self.profile.currentIndex());self._applied_film=f
            self.decoder.set_grade(self.grades());self.decoder.set_bypass(self.before.isChecked())
            if not self.playing:self.redraw()
        except Exception as e:self.status.setText(str(e))
    def reset_grade(self):
        for s,v in zip(self.spins,GRADE_DEFAULTS):s.setValue(v)
    def seek_slider(self):self.seek_to(self.timeline.value())
    def seek_to(self,frame):
        if not self.decoder:return
        self.stop();self.quality_changed()
        try:
            if not self.decoder.seek(max(0,min(frame,self.frames-1))/self.fps):raise ValueError('No frame at requested position.')
            self.redraw()
        except Exception as e:self.status.setText(str(e))
    def step(self,direction):
        if self.decoder:self.seek_to(round(self.decoder.position*self.fps)+direction)
    def mark_in(self):
        if self.decoder:self.in_frame=min(round(self.decoder.position*self.fps),self.out_frame-1);self.trim_text()
    def mark_out(self):
        if self.decoder:self.out_frame=max(round(self.decoder.position*self.fps)+1,self.in_frame+1);self.trim_text()
    def trim_text(self):self.trim_label.setText(f'Trim: frames {self.in_frame}–{self.out_frame} (out exclusive) · {(self.out_frame-self.in_frame)/(self.fps or 1):.2f}s')
    def write_json(self,title,data):
        path,_=QFileDialog.getSaveFileName(self,title,'','JSON (*.json)')
        if path:Path(path).write_text(json.dumps(data,indent=2))
    def save_preset(self):
        try:self.write_json('Save grade preset',{'version':2,'grade':self.grades(),'film':self.films()})
        except Exception as e:self.message(e)
    def load_preset(self):
        path,_=QFileDialog.getOpenFileName(self,'Load grade preset','','JSON (*.json)')
        if not path:return
        try:
            data=json.loads(Path(path).read_text());values=validate_grade(data['grade'])
            if data.get('version') not in (1,2):raise ValueError('Unsupported preset version.')
            film=validate_film(data.get('film') if data['version']==2 else None,self.profile.currentIndex())
            for s,v in zip(self.spins,values):s.setValue(v)
            self.set_film_settings(film)
        except Exception as e:self.message(e)
    def project(self):return {'version':2,'film':self.films(),'source':self.filename,'profile':self.profile.currentIndex(),'grade':self.grades(),'in_frame':self.in_frame,'out_frame':self.out_frame,'output':{'transfer':'hlg','bitrate':self.bitrate.value(),'quality':self.cq.value() if self.mode.currentIndex() else -1},'approximate_camera_transform':self.profile.currentIndex()==4}
    def save_project(self):
        if not self.filename:return
        try:self.write_json('Save project',self.project())
        except Exception as e:self.message(e)
    def open_project(self):
        path,_=QFileDialog.getOpenFileName(self,'Open project','','JSON (*.json)')
        if not path:return
        try:
            data=json.loads(Path(path).read_text());grade=validate_grade(data['grade'])
            if data.get('version') not in (1,2) or data['profile'] not in (1,2,3,4):raise ValueError('Unsupported project settings.')
            film=validate_film(data.get('film') if data['version']==2 else None,data['profile'])
            v,fmt=inspect_video(data['source']);fps=float(Fraction(v['avg_frame_rate']));frames=int(v.get('nb_frames') or round(float(v.get('duration',fmt['duration']))*fps))
            start=int(data['in_frame']);end=int(data['out_frame']);o=data['output']
            if not 0<=start<end<=frames:raise ValueError('Invalid project trim range.')
            if o.get('transfer')!='hlg' or type(o['bitrate']) is not int or not 1<=o['bitrate']<=2000 or type(o['quality']) is not int or not -1<=o['quality']<=51:raise ValueError('Invalid project export settings.')
            self.select_video(data['source']);self.profile.setCurrentIndex(data['profile']);self.set_film_settings(film)
            for s,v in zip(self.spins,grade):s.setValue(v)
            self.in_frame=int(data['in_frame']);self.out_frame=int(data['out_frame'])
            if not 0<=self.in_frame<self.out_frame<=self.frames:raise ValueError('Invalid project trim range.')
            o=data['output'];self.bitrate.setValue(o['bitrate']);self.mode.setCurrentIndex(1 if o['quality']>=0 else 0)
            if o['quality']>=0:self.cq.setValue(o['quality'])
            self.trim_text();self.load_preview();self.seek_to(self.in_frame)
        except Exception as e:self.message(e)
    def export_video(self):
        if not self.decoder or self.loaded_profile!=self.profile.currentIndex():return
        path,_=QFileDialog.getSaveFileName(self,'Export 10-bit HLG',str(Path(self.filename).with_name(Path(self.filename).stem+'_HLG.mp4')),'MP4 (*.mp4)')
        if not path:return
        if Path(path).exists():self.message('Choose a new output filename. Existing files are not overwritten.');return
        self.start_export(path)
    def start_export(self,path):
        self.stop();self.before.setChecked(False);self.apply_grade();self.jobdir=tempfile.TemporaryDirectory(prefix='hdr-studio-');job=self.project();job.update(target=str(Path(path).resolve()),bitrate=self.bitrate.value(),quality=self.cq.value() if self.mode.currentIndex() else -1,cancel_file=str(Path(self.jobdir.name)/'cancel'));self.cancel_path=Path(job['cancel_file']);settings=Path(self.jobdir.name)/'job.json';settings.write_text(json.dumps(job));self.process=QProcess(self);self.process.setWorkingDirectory(str(ROOT));self.process.readyReadStandardOutput.connect(self.read_progress);self.process.readyReadStandardError.connect(self.read_stderr);self.process.finished.connect(self.export_finished);self.process.errorOccurred.connect(self.export_process_error);self.export_result=None;self.stderr='';self.stdout='';self.source_row.setEnabled(False);self.panel.setEnabled(False);self.export_button.setEnabled(False);self.cancel_button.setEnabled(True);self.timeline.setEnabled(False);self.set_transport_enabled(False);self.progress.setValue(0);self.status.setText('Starting NVIDIA export…');self.process.start(sys.executable,[str(ROOT/'export_worker.py'),str(settings)])
    def set_transport_enabled(self,value):
        for widget in self.transport_buttons+[self.before,self.preview_quality,self.mode,self.bitrate,self.cq]+self.zoom_widgets:widget.setEnabled(value)
        self.refresh_preview_navigation()
    def read_progress(self):
        self.stdout+=bytes(self.process.readAllStandardOutput()).decode(errors='replace')
        while '\n' in self.stdout:
            line,self.stdout=self.stdout.split('\n',1)
            try:
                data=json.loads(line)
                if 'percent' in data:self.progress.setValue(int(data['percent']))
                if 'phase' in data:self.export_status.setText(data['phase']+(f" · {data['fps']:.1f} fps" if 'fps' in data else ''))
                if 'path' in data or 'error' in data:self.export_result=data
            except (ValueError,KeyError):pass
    def read_stderr(self):self.stderr=(self.stderr+bytes(self.process.readAllStandardError()).decode(errors='replace'))[-6000:]
    def cancel_export(self):
        if self.process:self.cancel_path.touch();self.cancel_button.setEnabled(False);self.status.setText('Cancelling export…')
    def export_process_error(self,error):
        if error==QProcess.ProcessError.FailedToStart:self.stderr='Could not start the export worker.';self.export_finished(1)
    def export_finished(self,code,*_):
        self.read_progress();result=self.export_result or {};process=self.process;self.process=None;process.deleteLater();self.jobdir.cleanup();self.jobdir=None;self.source_row.setEnabled(True);self.panel.setEnabled(True);self.export_button.setEnabled(True);self.cancel_button.setEnabled(False);self.timeline.setEnabled(True);self.set_transport_enabled(True)
        if code==0 and result.get('path'):self.export_status.setText('Export saved: '+result['path']);self.progress.setValue(100)
        elif result.get('cancelled'):self.export_status.setText('Export cancelled. No completed output was created.');self.progress.setValue(0)
        else:self.export_status.setText('Export failed');self.message(result.get('error') or self.stderr or 'Export worker failed.')
        if self.close_pending:self.close()
    def closeEvent(self,event):
        if self.process:self.close_pending=True;self.cancel_export();event.ignore();return
        self.timer.stop();self.idle_timer.stop();self.decoder=None;gc.collect();event.accept()

def main():
    app=QApplication(sys.argv);window=Window();window.show();return app.exec()

if __name__=='__main__':sys.exit(main())
