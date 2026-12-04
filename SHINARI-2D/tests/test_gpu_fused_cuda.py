"""Fused CUDA numerical checks; all marked skipped without CuPy/CUDA.
Run in the GPU worker environment with --noconftest -rA -s.
No product core/GUI imports are used. CPU skip is not GPU acceptance.
"""
from __future__ import annotations
import time
import numpy as np
import pytest
try:
    import cupy as cp
except ModuleNotFoundError:
    cp=None
    _SKIP_REASON='CuPy is not installed in this environment'
else:
    try:
        _SKIP_REASON='' if cp.cuda.runtime.getDeviceCount()>=1 else 'no CUDA device'
    except Exception:
        _SKIP_REASON='CUDA runtime unavailable'
pytestmark=pytest.mark.skipif(bool(_SKIP_REASON),reason=_SKIP_REASON or 'CUDA device available')
from src.gpu_worker.shinari_gpu_zncc.fused_backend import CupyFusedZNCCMatcher,FusedZNCCOptions
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.cpu_backend import OpenCVCPUZNCCMatcher
from src.gpu_worker.shinari_gpu_zncc.adapter import ShinariZNCCAdapter,ZNCCIntegrationMode
from src.gpu_worker.shinari_gpu_zncc.errors import UnsupportedWorkloadError,failure_code
from src.gpu_worker.shinari_gpu_zncc.reference import displacements_from_compact
from tests.icgn_truth_support import TruthImageGenerator,TruthCase
from tests.native_input_support import dense_pattern_pair,to_uint8


def worker_float32_constants(image_u8):
    """Return the offset and the power-of-two exponent that the product engine would use."""
    offset = float(np.rint(image_u8.mean(dtype=np.float64)))
    std = float(image_u8.std(dtype=np.float64))
    exponent = int(np.floor(np.log2(64.0 / std))) if std > 0.0 else 0
    return offset, exponent


def to_worker_float32(image_u8, constants=None):
    """Mean-centre a uint8 image and scale it by a power of two, as the product engine does."""
    offset, exponent = worker_float32_constants(image_u8) if constants is None else constants
    return (image_u8.astype(np.float32) - np.float32(offset)) * np.float32(2.0 ** exponent)


def _generator(kind='A',size=None):
    side=(384 if kind=='B' else 512) if size is None else size
    kwargs=dict(density=.10,sigma_range=(.8,1.3)) if kind=='B' else {}
    return TruthImageGenerator((side,side),seed=20261006,**kwargs)


def _raw_pair(kind='A',size=None,u=3.,v=-2.):
    gen=_generator(kind,size)
    factor=.4/float(gen.reference_float.max())
    return (np.float32(2.6+factor*gen.reference_float),
            np.float32(2.6+factor*gen.current_float(TruthCase.make_translation(u,v))))


def _grid(size,s,r,step=10,interior=False,shift=(0.,0.)):
    half=s//2
    x=np.arange(half,size-half,step,dtype=np.float64)
    y=np.arange(half,size-half,step,dtype=np.float64)
    xx,yy=np.meshgrid(x,y); centers=np.column_stack((xx.ravel(),yy.ravel()))
    # The moved subset must lie in the image for exact integer-truth assertions.
    lo=half; hi=size-half-1
    keep=((centers[:,0]+shift[0]>=lo)&(centers[:,0]+shift[0]<=hi)&
          (centers[:,1]+shift[1]>=lo)&(centers[:,1]+shift[1]<=hi))
    if interior:
        border=half+r
        keep&=((centers[:,0]>=border)&(centers[:,0]<=size-border-1)&
               (centers[:,1]>=border)&(centers[:,1]<=size-border-1))
    return centers[keep]


def _matcher(reference,centers,s,r):
    return CupyFusedZNCCMatcher(reference,centers,ZNCCGeometry(s,r),
        options=FusedZNCCOptions(threads_per_block=512))


def _assert_integer(result,r,u=3,v=-2):
    assert bool(np.all(result.valid))
    np.testing.assert_array_equal(result.peak_x,np.full(len(result.valid),r+u))
    np.testing.assert_array_equal(result.peak_y,np.full(len(result.valid),r+v))


def _zncc64(reference,current,x,y,s,dx,dy):
    h=s//2
    t=reference[y-h:y+h+1,x-h:x+h+1].astype(np.float64)
    q=current[y+dy-h:y+dy+h+1,x+dx-h:x+dx+h+1].astype(np.float64)
    assert t.shape==q.shape==(s,s)
    t-=t.mean();q-=q.mean()
    den=np.sqrt(np.sum(t*t)*np.sum(q*q))
    return float(np.sum(t*q)/den) if den>0 else 0.


@pytest.mark.parametrize('kind,s,r',[('B',9,45),('A',21,30),('A',41,20)])
def test_float32_integer_peaks_match_the_shift(kind,s,r):
    ref,cur=_raw_pair(kind)
    centers=_grid(ref.shape[0],s,r,interior=True,shift=(3.,-2.))
    assert len(centers)>0
    with _matcher(ref,centers,s,r) as matcher: result=matcher.match(cur)
    _assert_integer(result,r)
    expected=np.asarray([[_zncc64(ref,cur,int(x),int(y),s,dx,dy)
                         for dx,dy in [(3,-2),(2,-2),(4,-2),(3,-3),(3,-1)]]
                         for x,y in centers])
    assert np.max(np.abs(result.cross.astype(np.float64)-expected))<=.0001
    assert np.max(np.abs(result.score.astype(np.float64)-expected[:,0]))<=.0001


def test_image_border_windows_use_the_in_image_mean():
    ref,cur=_raw_pair('B')
    centers=_grid(384,9,45,shift=(3.,-2.))
    assert np.any(np.min(np.column_stack((centers,383-centers)),axis=1)<=49)
    with _matcher(ref,centers,9,45) as matcher: result=matcher.match(cur)
    _assert_integer(result,45)


def test_large_subset_count_index_does_not_overflow():
    ref,cur=_raw_pair('A',2048)
    centers=_grid(2048,101,5,step=4)
    assert len(centers)==237169 and len(centers)*101**2>2**31-1
    try:
        matcher=_matcher(ref,centers,101,5)
    except Exception as exc:
        if failure_code(exc)=='out_of_memory': pytest.skip('not enough GPU memory')
        raise
    with matcher: full=matcher.match(cur)
    with _matcher(ref,centers[-1000:],101,5) as tail_matcher: tail=tail_matcher.match(cur)
    np.testing.assert_array_equal(full.peak_x[-1000:],tail.peak_x)
    np.testing.assert_array_equal(full.peak_y[-1000:],tail.peak_y)
    np.testing.assert_array_equal(full.valid[-1000:],tail.valid)


@pytest.mark.parametrize('s,r',[(9,1),(9,70),(21,63),(41,51),(61,38),(81,22),(101,5),(105,1)])
def test_geometry_sweep_compiles_and_reports_limits(s,r):
    size=max(384,4*(s+2*r))
    gen=_generator('B',size)
    ref,_cur,_truth=gen.pair(TruthCase.make_translation(3.,-2.))
    ref=to_worker_float32(ref)
    centers=np.asarray([[size//2,size//2]],np.float64)
    start=time.perf_counter()
    with _matcher(ref,centers,s,r) as matcher:
        elapsed=time.perf_counter()-start
        max_shared=int(matcher.device.attributes['MaxSharedMemoryPerBlockOptin'])
    print(f'CUDA_GEOMETRY S={s} R={r} seconds={elapsed} max_shared={max_shared}')
    assert elapsed<=20.
    assert max_shared>=98304


def test_low_texture_frame_completes_on_cuda_with_cpu_peak_policy():
    ref,cur=_raw_pair('A')
    mid=ref.shape[0]//2
    cur=ref.copy();cur[mid-30:mid+30,mid-30:mid+30]=np.float32(2.8)
    # Floating native input uses its reference mean, without integer rounding.
    offset=np.float32(ref.mean(dtype=np.float64))
    scale=np.float32(2.**np.floor(np.log2(64./ref.std(dtype=np.float64))))
    ref,cur=((a-offset)*scale for a in (ref,cur))
    centers=_grid(512,21,12)
    with _matcher(ref,centers,21,12) as matcher:
        gpu=matcher.match(cur)
    with OpenCVCPUZNCCMatcher(ref,centers,ZNCCGeometry(21,12),n_workers=1) as matcher:
        cpu=matcher.match(cur)
    assert gpu.actual_device=='cuda:0' and gpu.cpu_verified_subsets==0
    np.testing.assert_array_equal(gpu.peak_x,cpu.peak_x)
    np.testing.assert_array_equal(gpu.peak_y,cpu.peak_y)
    np.testing.assert_allclose(gpu.score,cpu.score,atol=1e-5,rtol=0,equal_nan=True)


@pytest.mark.parametrize('s,r',[(17,50),(21,12),(41,20)])
def test_bright_low_contrast_uint8_matches_cpu(s,r):
    ref,frames=dense_pattern_pair(20261008,384,384,[(.25,.37)])
    ref=to_uint8(ref,245,2.5);cur=to_uint8(frames[0],245,2.5)
    constants=worker_float32_constants(ref)
    ref,cur=to_worker_float32(ref,constants),to_worker_float32(cur,constants)
    centers=_grid(384,s,r,interior=True,shift=(.25,.37))
    with _matcher(ref,centers,s,r) as matcher: gpu=matcher.match(cur)
    with OpenCVCPUZNCCMatcher(ref,centers,ZNCCGeometry(s,r),n_workers=1) as matcher: cpu=matcher.match(cur)
    np.testing.assert_array_equal(gpu.valid,cpu.valid)
    gu,gv=displacements_from_compact(gpu,ZNCCGeometry(s,r),'parabola')
    cu,cv=displacements_from_compact(cpu,ZNCCGeometry(s,r),'parabola')
    valid=np.isfinite(gu)&np.isfinite(gv)&np.isfinite(cu)&np.isfinite(cv)
    assert np.any(valid)
    delta=np.maximum(np.abs(gu[valid]-cu[valid]),np.abs(gv[valid]-cv[valid]))
    assert np.percentile(delta,99)<=.001
    assert np.max(delta)<=.2


@pytest.mark.parametrize('s,r',[(21,12),(17,50)])
@pytest.mark.parametrize('method',['parabola','gaussian'])
def test_edge_rows_match_cpu(s,r,method):
    gen=_generator('B',200)
    ref,cur,_=gen.pair(TruthCase.make_translation(.30,.20))
    constants=worker_float32_constants(ref)
    ref,cur=to_worker_float32(ref,constants),to_worker_float32(cur,constants)
    centers=_grid(200,s,r)
    args=dict(subset_size=s,search_range=r,mode=ZNCCIntegrationMode(),cpu_workers=1)
    with ShinariZNCCAdapter(ref,centers,backend='cpu',**args) as adapter:
        cpu=adapter.process_frame(cur,subpixel_method=method)
    with ShinariZNCCAdapter(ref,centers,backend='cuda',fused_options=FusedZNCCOptions(threads_per_block=512),**args) as adapter:
        gpu=adapter.process_frame(cur,subpixel_method=method)
    np.testing.assert_array_equal(gpu.valid,cpu.valid)
    for g,c in [(gpu.u,cpu.u),(gpu.v,cpu.v)]:
        assert np.array_equal(np.isfinite(g),np.isfinite(c))
        valid=np.isfinite(g)&np.isfinite(c);assert np.any(valid)
        delta=np.abs(g[valid]-c[valid])
        assert np.percentile(delta,99)<=.001
        assert np.max(delta)<=.2
