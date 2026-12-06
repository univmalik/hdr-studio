"""Versioned film settings and small CPU calibration uploads; frames stay on GPU."""
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
import math
import numpy as np

STOCKS = ('none', 'gold200', 'ektar100')
LUT = Path(__file__).parent / 'assets' / 'DJI_OSMO_Action_6_D-LogM_to_Rec709.cube'
EFFECTS = {'halation': (0, 1000), 'halation_size': (.25, 4),
           'grain': (0, 1000), 'grain_size': (.25, 4), 'acutance': (0, 1000),
           'softness': (0, 100), 'softness_size': (.25, 8),
           'bloom_strength': (0, 100), 'bloom_size': (1, 80),
           'bloom_threshold': (0, 1000), 'vignette_strength': (0, 100),
           'vignette_radius': (0, .95), 'vignette_feather': (.05, 1)}

def defaults(stock='none'):
    if stock not in STOCKS:
        raise ValueError('Unknown film stock.')
    return dict(stock=stock, treatment='balanced', seed=2008 if stock=='ektar100' else 1948,
                halation_enabled=True, halation=100., grain_enabled=True, grain=100.,
                acutance_enabled=True, acutance=100., softness=90. if stock=='ektar100' else 82.,
                halation_size=1., grain_size=1., softness_size=1.,
                bloom_enabled=False, bloom_strength=15., bloom_size=24., bloom_threshold=203.,
                vignette_enabled=False, vignette_strength=20., vignette_radius=.45, vignette_feather=.55)

def validate_film(value=None, profile=None):
    if value is None:
        return defaults()
    if not isinstance(value, dict) or value.get('stock') not in STOCKS:
        raise ValueError('Invalid film settings.')
    result=defaults(value['stock'])
    if set(value)-set(result):
        raise ValueError('Unknown film setting.')
    result.update(value)
    if result['treatment'] not in ('balanced','shadow_open') or (result['stock']!='gold200' and result['treatment']!='balanced'):
        raise ValueError('Shadow-open is available only for Gold 200.')
    if profile is not None and result['stock']!='none' and profile!=4:
        raise ValueError('Film presets require confirmed Action 6 D-Log M footage.')
    for key,(lo,hi) in EFFECTS.items():
        if isinstance(result[key],bool) or not isinstance(result[key],(int,float)) or not math.isfinite(result[key]) or not lo<=result[key]<=hi:
            raise ValueError(f'Invalid film value: {key}.')
        result[key]=float(result[key])
    for key in ('halation_enabled','grain_enabled','acutance_enabled','bloom_enabled','vignette_enabled'):
        if type(result[key]) is not bool:
            raise ValueError(f'Invalid film switch: {key}.')
    if type(result['seed']) is not int or not 0<=result['seed']<=2147483647:
        raise ValueError('Film grain seed must be an integer from 0 to 2147483647.')
    return result

def adjusted_config(original, f):
    """Apply creative controls without changing the stock's 100% / 1x defaults."""
    c=deepcopy(original)
    c.film_psf_strength=f['softness']/100
    c.film_psf_sigma_mm*=f['softness_size']
    c.halation_strength*=f['halation']/100 if f['halation_enabled'] else 0
    c.halation_sigma_mm=tuple(s*f['halation_size'] for s in c.halation_sigma_mm)
    c.grain_strength*=f['grain']/100 if f['grain_enabled'] else 0
    if f['stock']=='gold200':c.grain_spatial_sigma_mm*=f['grain_size']
    else:
        c.grain_fine_sigma_mm*=f['grain_size'];c.grain_clump_sigma_mm*=f['grain_size']
    c.adjacency_amount*=f['acutance']/100 if f['acutance_enabled'] else 0
    return c

@lru_cache(maxsize=3)
def model(stock, treatment='balanced'):
    if stock=='gold200':
        import film_gold as module
        cfg=module.Film35Config()
        if treatment=='shadow_open':
            cfg.exposure_stops=.75; cfg.display_exposure_stops=-.4
            cfg.black_nits=.03; cfg.gray_nits=36.
            cfg.toe_k[:]=2.8; cfg.shoulder_k[:]=2.8
    else:
        import film_ektar as module
        cfg=module.Film35ConfigV2()
    transform=module.build_approx_dlogm_transform(LUT)
    module.configure_hdr_film_space(cfg)
    if stock=='ektar100': cfg.scene_white_linear=transform.peak_scene_linear
    return module,cfg,transform

@lru_cache(maxsize=24)
def _payload(items):
    f=dict(items); m,original,t=model(f['stock'],f['treatment']); c=adjusted_config(original,f)
    p=np.zeros((64,4),np.float32)
    def put(i,x):
        a=np.asarray(x,dtype=np.float32).ravel();p[i,:len(a)]=a
    gold=f['stock']=='gold200'
    put(0,[1 if gold else 2,c.exposure_stops,c.display_exposure_stops,.6 if f['treatment']=='shadow_open' else 0])
    for i,a in enumerate((c.dmin,c.gamma_d,c.toe_x,c.shoulder_x,c.toe_k,c.shoulder_k,m.density_at_reference(c),m.density_slope_per_stop_at_reference(c)),1): put(i,a)
    for i,row in enumerate(c.scan_render_matrix,9):put(i,row)
    put(12,[*c.halation_base_coeff,c.halation_strength])
    put(13,[*c.halation_weights,c.film_psf_strength,0])
    put(14,[*c.adjacency_amount,c.grain_strength]);put(15,c.grain_sigma_d_mid)
    for i,row in enumerate(np.linalg.cholesky(c.grain_corr),16):put(i,row)
    put(19,c.gamma_d*(c.shoulder_x-c.toe_x))
    if gold:
        scan=m.build_scan_calibration(c)
        grid=np.stack([np.linspace(c.dmin[j],c.dmin[j]+p[19,j],16384) for j in range(3)],axis=-1)
        table=np.ones((16384,4),np.float32)
        for j in range(3):table[:,j]=np.interp(grid[:,j],scan.density_grids[j],scan.positive_grids[j])
        power,a=m.tone_curve_parameters(c,scan.positive_white)
        put(25,[c.black_nits,c.gray_nits,c.diffuse_white_nits,c.peak_nits]);put(26,[power,a,c.warmth,c.balanced_saturation])
        camera=np.pad(t.matrix_to_rec2020,((0,0),(0,3)))
    else:
        floor,target,_=m.positive_Calibration_anchors(c)
        put(20,[*floor,target]);put(21,[c.interimage_sat,c.interimage_center_stops,c.interimage_width_stops,c.highlight_desat_blend])
        for i,row in enumerate(c.dir_coupling_matrix,22):put(i,row)
        put(25,[0,0,203,1000]);table=np.zeros((1,4),np.float32)
        camera=t.rpcc_to_rec2020
        put(35,c.halation_narrow_source);put(36,c.halation_wide_source)
        for start,mat in ((37,m.M1_2020_TO_LMS),(40,m.M1_LMS_TO_2020),(43,m.M2_LMS_TO_OKLAB),(46,m.M2_OKLAB_TO_LMS)):
            for i,row in enumerate(mat,start):put(i,row)
    for j,row in enumerate(camera):put(28+j*2,row[:3]);put(29+j*2,row[3:])
    put(34,[t.low_slope,t.high_slope,t.curve_values[-1],t.curve_values[0]])
    put(49,[f['bloom_strength']/100 if f['bloom_enabled'] else 0,f['bloom_size'],f['bloom_threshold'],0])
    put(50,[f['vignette_strength']/100 if f['vignette_enabled'] else 0,f['vignette_radius'],f['vignette_feather'],0])
    # Film-plane sigmas are converted to processing pixels by the native renderer.
    fine=c.grain_spatial_sigma_mm if gold else c.grain_fine_sigma_mm
    clump=np.zeros(3) if gold else c.grain_clump_sigma_mm
    spatial=[*c.film_psf_sigma_mm,*c.halation_sigma_mm,c.adjacency_sigma_mm,*fine,*clump,c.scanner_sigma_px]
    return dict(params=p.ravel().tolist(),spatial=np.asarray(spatial).tolist(),scanner=table.ravel().tolist(),
                curve=t.curve_values.tolist(),seed=f['seed'])

def set_film(engine,value=None,profile=4):
    f=validate_film(value,profile)
    if f['stock']=='none':engine.set_film({});return
    engine.set_film(_payload(tuple(sorted(f.items()))))

def reference(encoded, settings):
    """CPU validation oracle; never used for playback or export."""
    f=validate_film(settings,4);m,original,t=model(f['stock'],f['treatment']);c=adjusted_config(original,f)
    rng=np.random.default_rng(f['seed'])
    if f['stock']=='ektar100': return m.film_process_frame_hlg_v2(encoded,c,rng,t)
    scene=m.approximate_dlogm_to_rec2020(encoded,t)
    if f['treatment']=='shadow_open':
        y=np.sum(scene*m.REC2020_LUMA,axis=-1,keepdims=True)
        scene*=np.exp2(.6*(1-np.clip(y/.18,0,1))**2)
    scene*=np.float32(2**c.exposure_stops);scene=m.balanced_capture(scene,c)
    density,stops=m.film_density_from_scene(scene,c);density=m.balanced_adjacency(density,c)
    if c.grain_strength>0:density+=m.generate_correlated_grain(density.shape,stops,c,rng)*m.grain_formation_envelope(density,c)
    if c.scanner_sigma_px>.05:density=m.balanced_blur(density,c.scanner_sigma_px)
    scan=m.build_scan_calibration(c)
    return m.render_balanced_hlg(m.calibrated_positive(density,scan),c,scan.positive_white)
