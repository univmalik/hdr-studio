"""Camera transform construction. No video frames are processed in Python."""
from pathlib import Path
import hashlib
import numpy as np

LUT_HASH = '1972eb9b05699ba19d4aaa67aaa5fb00b46935c60ba9219183289f79e044cbb2'
TO_2020 = np.array([[.6274039,.3292830,.0433131],[.0690973,.9195404,.0113623],[.0163914,.0880133,.8955953]])
GRADE_DEFAULTS = [0,0,1,1,0,0,0,0,0,6500,0,0]

def dlog_transform():
    """Existing LUT-derived approximation, including its artistic 3-stop expansion."""
    path = Path(__file__).parent/'assets'/'DJI_OSMO_Action_6_D-LogM_to_Rec709.cube'
    if hashlib.sha256(path.read_bytes()).hexdigest() != LUT_HASH:
        raise ValueError('The model-specific DJI LUT is missing or has changed.')
    rows=[]
    for line in path.read_text().splitlines():
        parts=line.split()
        if len(parts)==3:
            try: rows.append([float(v) for v in parts])
            except ValueError: pass
    payload=np.array(rows,dtype=np.float64)
    if payload.shape != (33**3,3) or not np.isfinite(payload).all():
        raise ValueError('Invalid Action 6 LUT payload')
    def linear(v):
        return np.where(v<.081,v/4.5,np.maximum((v+.099)/1.099,0)**(1/.45))
    axis=np.linspace(0,1,33)
    diagonal=payload.reshape(33,33,33,3)[np.arange(33),np.arange(33),np.arange(33)]
    neutral=np.maximum.accumulate(linear(diagonal)@np.array([.2126,.7152,.0722]))
    gray=float(np.interp(.18,neutral,axis))
    grid=np.linspace(0,1,4097)
    t=np.clip((grid-gray)/(1-gray),0,1)
    curve=np.maximum.accumulate(np.interp(grid,axis,neutral)*np.exp2(3*t*t*(3-2*t)))
    b,g,r=np.meshgrid(axis,axis,axis,indexing='ij')
    encoded=np.stack([r,g,b],axis=-1).reshape(-1,3)
    expanded=np.interp(encoded,grid,curve)
    target=linear(payload)@TO_2020.T
    mask=((encoded>=.125)&(encoded<=.4375)&(payload>.001)&(payload<.999)).all(axis=1)
    x=expanded[mask]; y=target[mask]
    if len(x)<100: raise ValueError('Insufficient unclipped camera LUT samples')
    matrix=[]
    for channel in range(3):
        c=np.linalg.lstsq(x[:,:2]-x[:,2,None],y[:,channel]-x[:,2],rcond=None)[0]
        matrix.append([c[0],c[1],1-c.sum()])
    return curve.astype('float32').tolist(),np.array(matrix,dtype='float32').ravel().tolist()

def configure(engine, profile, grade=None, film=None):
    from film import validate_film
    film=validate_film(film,profile)
    shader=(Path(__file__).parent/'grading.hlsl').read_text()+'\n'+(Path(__file__).parent/'film.hlsl').read_text()
    engine.configure(profile,shader)
    if profile==4:
        curve,matrix=dlog_transform()
        engine.set_dlog(curve,matrix)
    engine.set_grade(grade or GRADE_DEFAULTS)

    from film import set_film
    set_film(engine,film,profile)
