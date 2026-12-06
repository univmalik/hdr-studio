"""Validate paused navigation, actual GPU preview pixels and export framing."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from PySide6.QtCore import QPoint,QPointF,Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication
import numpy as np
from editor import Window,ROOT,BIN
from preview_view import PreviewView

def main(source):
    # Cursor anchoring and image boundaries independent of the UI/rendering code.
    view=PreviewView();geometry=(800,450,3840,2160);anchor=(600,150)
    view.set_zoom(2,*geometry,anchor=anchor)
    iw,ih=view.size(*geometry)
    assert abs(view.x+(anchor[0]-400)/iw-.75)<1e-12
    assert abs(view.y+(anchor[1]-225)/ih-1/3)<1e-12
    view.pan(1e6,-1e6,*geometry);assert np.allclose((view.x,view.y),(.25,.75))
    view.set_zoom(.05,*geometry);assert (view.x,view.y)==(.5,.5)
    app=QApplication([]);w=Window();w.show();errors=[];w.message=lambda e:errors.append(str(e))
    folder=Path(tempfile.mkdtemp(prefix='preview-validation-',dir=ROOT));report={'folder':str(folder)}
    try:
        app.processEvents();assert not w.zoom_spin.isEnabled()
        w.select_video(source);w.film_profile_button.click();app.processEvents();assert w.decoder and not errors,errors
        d=w.decoder;frame=d.position;decoded=d.count
        assert w.zoom_spin.isEnabled() and d.cpu_readbacks==0
        # Deliver the same events used by the mouse wheel and drag gestures.
        point=QPointF(w.surface.width()*.55,w.surface.height()*.45)
        event=QWheelEvent(point,point,QPoint(),QPoint(0,120),Qt.MouseButton.NoButton,Qt.KeyboardModifier.NoModifier,Qt.ScrollPhase.NoScrollPhase,False)
        app.sendEvent(w.surface,event);assert abs(w.view.zoom-1.25)<1e-9
        w.zoom_spin.setValue(4);assert w.can_pan_preview()
        before=w.view.x;start=QPoint(w.surface.width()//2,w.surface.height()//2)
        QTest.mousePress(w.surface,Qt.MouseButton.LeftButton,pos=start)
        QTest.mouseMove(w.surface,start+QPoint(55,20),20)
        QTest.mouseRelease(w.surface,Qt.MouseButton.LeftButton,pos=start+QPoint(55,20))
        assert w.view.x<before and w.surface.drag_position is None
        assert d.position==frame and d.count==decoded and d.cpu_readbacks==0
        report['wheel_and_drag_keep_frame']=True
        # Compare rendered scRGB pixels against bilinear sampling of the full master.
        w.set_preview_zoom(8);w.pan_preview(-90,30);master_bytes=d.read_master()
        h,wi=w.metadata['height'],w.metadata['width']
        master=np.frombuffer(master_bytes,np.float16).reshape(h,wi,4)[...,:3].astype(np.float32)
        raw=d.read_preview();pw,ph=d.preview_size
        actual=np.frombuffer(raw,np.float16).reshape(ph,pw,4)[...,:3].astype(np.float32)
        ox,oy,sx,sy=d.preview_region
        ys,xs=np.meshgrid(np.linspace(ph*.1,ph*.9,24).astype(int),np.linspace(pw*.1,pw*.9,32).astype(int),indexing='ij')
        xx=(ox+(xs+.5)/pw*sx)*wi-.5;yy=(oy+(ys+.5)/ph*sy)*h-.5
        x0=np.floor(xx).astype(int);y0=np.floor(yy).astype(int);tx=(xx-x0)[...,None];ty=(yy-y0)[...,None]
        x1=np.clip(x0+1,0,wi-1);y1=np.clip(y0+1,0,h-1);x0=np.clip(x0,0,wi-1);y0=np.clip(y0,0,h-1)
        rgb=(master[y0,x0]*(1-tx)+master[y0,x1]*tx)*(1-ty)+(master[y1,x0]*(1-tx)+master[y1,x1]*tx)*ty
        matrix=np.array([[1.660491,-.587641,-.072850],[-.124550,1.132900,-.008349],[-.018151,-.100579,1.118730]])
        if d.hdr_active:expected=(rgb@matrix.T)/80
        else:
            y=rgb@np.array([.2627,.678,.0593]);expected=np.clip((rgb/(1+y[...,None]/100))@matrix.T/100,0,1)
        error=np.abs(actual[ys,xs]-expected)
        report['preview_pixel_mean_error']=float(error.mean());report['preview_pixel_max_error']=float(error.max())
        assert error.mean()<.005 and error.max()<.05,report
        assert d.read_master()==master_bytes
        # 1:1 uses physical display pixels, including Windows scaling.
        w.reset_preview_view();w.preview_quality.setCurrentIndex(3);w.native_view_button.click();assert w.scale==1
        width,height,sw,sh=w.preview_geometry()
        pw,ph=d.preview_size;ox,oy,sx,sy=d.preview_region
        assert abs(sx*sw/pw-1)<1e-6 and abs(sy*sh/ph-1)<1e-6
        assert abs(ox*sw-round(ox*sw))<.001 and abs(oy*sh-round(oy*sh))<.001
        w.resize(1200,840);app.processEvents();w.redraw()
        pw,ph=d.preview_size;ox,oy,sx,sy=d.preview_region
        assert abs(sx*sw/pw-1)<1e-6 and abs(sy*sh/ph-1)<1e-6
        w.preview_quality.setCurrentIndex(3);w.set_preview_zoom(4);assert w.scale==1
        saved=(w.view.zoom,w.view.x,w.view.y);reads=d.cpu_readbacks
        w.toggle_play();assert not w.zoom_spin.isEnabled() and np.allclose(d.view,(1,.5,.5))
        w.toggle_play();assert w.zoom_spin.isEnabled() and np.allclose(d.view,saved)
        assert d.position==frame and d.cpu_readbacks==reads
        w.resize(1120,800);app.processEvents();w.redraw()
        w.pan_preview(1e6,-1e6);w.view.clamp(*w.preview_geometry());assert np.allclose(d.view,(w.view.zoom,w.view.x,w.view.y),atol=.002)
        QTest.mouseDClick(w.surface,Qt.MouseButton.LeftButton,pos=QPoint(30,30))
        assert np.allclose(d.view,(1,.5,.5)) and w.view.zoom==1
        report['fit_native_pixels_resize_and_playback']=True
        # A preview crop must never affect the full-resolution encoded frame.
        w.preview_quality.setCurrentIndex(1);w.set_preview_zoom(4);w.pan_preview(-90,30)
        before_reads=d.cpu_readbacks
        def encode(name):
            target=folder/(name+'.mp4');d.start_export(str(target),75,-1);d.encode_current();d.finish_export()
            return subprocess.check_output([str(BIN/'ffmpeg.exe'),'-v','error','-i',str(target),'-map','0:v:0','-frames:v','1','-f','hash','-hash','sha256','pipe:1'],creationflags=subprocess.CREATE_NO_WINDOW)
        zoomed=encode('zoomed-preview');w.reset_preview_view();fitted=encode('fit-preview')
        assert zoomed==fitted and d.cpu_readbacks==before_reads
        report['export_pixels_unchanged']=True
        for stock in (1,2):
            w.film_stock.setCurrentIndex(stock);w.apply_grade();w.set_preview_zoom(4)
            original=d.read_master();reads=d.cpu_readbacks;w.pan_preview(60,15)
            assert d.cpu_readbacks==reads and d.read_master()==original
        report['both_film_masters_unchanged']=True
        w.seek_to(1);assert abs(w.view.zoom-4)<1e-9
        w.select_video(source);assert w.view.zoom==1 and not w.zoom_spin.isEnabled()
        assert not errors,errors
        report['errors']=[]
        (ROOT/'preview-results.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2),flush=True)
    finally:
        w.close()

if __name__=='__main__':main(sys.argv[1])
