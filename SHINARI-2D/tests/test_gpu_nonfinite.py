"""Nonfinite input boundaries; no CPU correlation fallback is permitted."""
import os
from types import SimpleNamespace

import numpy as np
import pytest

from src.gpu_worker.shinari_gpu_zncc import fused_backend as fb
from src.gpu_worker.shinari_gpu_zncc import patch_correlation as pc
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.errors import UnsupportedWorkloadError


GPU = pytest.mark.skipif(os.environ.get("SHINARI_TEST_CUDA") != "1",
                         reason="explicit real CUDA run required")


def test_nonfinite_gate_uses_current_search_patch_only():
    row = lambda a: SimpleNamespace(get=lambda: np.asarray(a))
    matcher = SimpleNamespace(n_valid=1, geometry=ZNCCGeometry(5, 1),
                              patch_x0=row([7]), patch_y0=row([7]))
    image = np.ones((24, 24), np.float32)
    image[0, 0] = np.nan
    check = fb.CupyFusedZNCCMatcher._validate_nonfinite_patches
    check(matcher, image)
    image[8, 8] = np.inf
    check(matcher, image)
    assert matcher.last_nonfinite_preprocessing["method"] == "dummy_nonfinite_propagation"
    assert matcher._nonfinite_geometry[0].dtype == np.uint8
    image[7:14, 7:14] = np.nan
    check(matcher, image)
    matcher.n_valid = 0
    check(matcher, image)
    assert matcher.last_nonfinite_preprocessing["method"] == "none"


def test_structural_mask_never_passes_real_values_or_template_to_opencv(monkeypatch):
    import cv2
    original=cv2.matchTemplate
    calls=[]
    def observe(image,template,method):
        assert method==cv2.TM_CCORR
        assert np.all(image[np.isfinite(image)]==1)
        assert np.all(template==1)
        calls.append(image.copy())
        return original(image,template,method)
    monkeypatch.setattr(cv2,"matchTemplate",observe)
    kinds=np.zeros((151,151),np.uint8)
    kinds[-1,-1]=1
    actual=fb.structural_nonfinite_mask(kinds,9)
    assert len(calls)==1 and np.isnan(calls[0][-1,-1])
    assert actual.shape==(143,143) and actual.dtype==np.uint8
    assert 0 < actual.sum() < actual.size
    with pytest.raises(ValueError):
        fb.structural_nonfinite_mask(np.random.default_rng(1).normal(size=(151,151)).astype(np.float32),9)


@pytest.mark.parametrize("score",[False,True])
def test_masked_source_preserves_plain_source_and_masks_each_scalar_call(score):
    import re
    fn=fb._score_kernel_source if score else fb._kernel_source
    plain=fn(ZNCCGeometry(9,71),tile_width=4,track_top_two=False,
        min_window_variance_fraction=1e-4,min_safe_peak_correlation=.5,
        unroll_corr_at=True,track_outside_max=True,patch_storage="global")
    masked=fb._nonfinite_kernel_source(plain)
    assert "response_zero_mask" not in plain
    assert "if (isfinite(shared_patch[k]))" in masked
    for arguments in re.findall(r"corr_at<(?:true|false)>\((.*?)\);",masked,re.S):
        assert arguments.strip().startswith("shared_patch, subset_mask,")
    assert "response_mask[candidate]" in masked


@pytest.mark.parametrize("order", [3,5])
@pytest.mark.parametrize("all_missing", [False,True])
def test_nonfinite_coefficient_oracle_matches_product_scipy(order,all_missing):
    spline_filter=pytest.importorskip("scipy.ndimage").spline_filter
    from src.gpu_worker.shinari_gpu_zncc import remap_emulation as em
    image=np.arange(64*64,dtype=np.float32).reshape(64,64)/np.float32(7.)
    image[3,4],image[61,59]=np.nan,np.inf
    if all_missing:
        image[:]=np.nan
    arr=image.astype(np.float64)
    finite=np.isfinite(arr)
    fill=float(np.median(arr[finite])) if finite.any() else 0.
    prepared=np.where(finite,arr,fill)
    expected=spline_filter(prepared,order=order,mode="mirror")
    actual=getattr(em,f"bspline{order}_prefilter")(prepared)
    assert actual.tobytes()==expected.tobytes()


@GPU
@pytest.mark.parametrize("kind", ["outside", "reference_nan", "reference_inf", "missing_current"])
def test_nonfinite_supported_cases_match_opencv(kind):
    import cv2
    image = np.random.default_rng(172).normal(0, 40, (96, 96)).astype(np.float32)
    reference, current = image.copy(), image.copy()
    reference[0, 0], current[0, 1] = np.nan, np.inf
    if kind == "reference_nan":
        reference[48, 48] = np.nan
    elif kind == "reference_inf":
        reference[48, 48] = np.inf
    elif kind == "missing_current":
        current[:] = np.nan
    before = reference.tobytes(), current.tobytes()
    template = reference[38:59, 38:59]
    patch = current[34:63, 34:63]
    expected = cv2.matchTemplate(patch, template, cv2.TM_CCOEFF_NORMED)
    _, best, _, peak = cv2.minMaxLoc(expected)
    x, y = peak
    cross = expected[[y, y, y, max(0, y-1), min(8, y+1)],
                     [x, max(0, x-1), min(8, x+1), x, x]]
    with fb.CupyFusedZNCCMatcher(reference, np.array([[48., 48.]]),
                                 ZNCCGeometry(21, 4)) as matcher:
        actual = matcher.match(current)
        at = matcher.score_seeded_positions(current, np.zeros((1, 2)),
                  np.array([peak], np.int32), np.ones(1, bool))
    assert actual.actual_device == "cuda:0" and actual.cpu_verified_subsets == 0
    assert actual.valid.tolist() == [True]
    assert (actual.peak_x[0], actual.peak_y[0]) == peak
    np.testing.assert_allclose(actual.score, [best], rtol=0, atol=1e-6)
    np.testing.assert_allclose(actual.cross[0], cross, rtol=0, atol=1e-6)
    assert at[0] == actual.cross[0, 0]
    assert before == (reference.tobytes(), current.tobytes())


@GPU
@pytest.mark.parametrize("subset,radius,where",[(9,71,"last"),(9,71,"center"),(21,65,"last"),(21,65,"center"),(41,64,"center")])
def test_mixed_nonfinite_gpu_values_peaks_and_no_real_cpu_matching(subset,radius,where,monkeypatch):
    import cv2
    size=subset+2*radius
    image=np.random.default_rng(173).normal(0,40,(size+12,size+12)).astype(np.float32)
    center=6+size//2
    half=subset//2
    current=image.copy()
    point=(5+size,5+size) if where=="last" else (center,center)
    current[point]=np.nan
    patch=current[6:6+size,6:6+size]
    template=image[center-half:center+half+1,center-half:center+half+1]
    response=cv2.matchTemplate(patch,template,cv2.TM_CCOEFF_NORMED)
    _,best,_,peak=cv2.minMaxLoc(response)
    x,y=peak; m=response.shape[0]
    cross=response[[y,y,y,max(0,y-1),min(m-1,y+1)],
                   [x,max(0,x-1),min(m-1,x+1),x,x]]
    original=cv2.matchTemplate
    def dummy_only(p,t,method):
        assert method==cv2.TM_CCORR and np.all(t==1)
        assert np.all(p[np.isfinite(p)]==1)
        return original(p,t,method)
    monkeypatch.setattr(cv2,"matchTemplate",dummy_only)
    before=current.tobytes()
    with fb.CupyFusedZNCCMatcher(image,np.array([[center,center]],np.float64),
            ZNCCGeometry(subset,radius), options=fb.FusedZNCCOptions(track_outside_max=True)) as matcher:
        finite_before=matcher.match(image)
        actual=matcher.match(current)
        metadata=dict(matcher.last_nonfinite_preprocessing)
        score=matcher.score_seeded_positions(current,np.zeros((1,2)),np.array([peak],np.int32),np.ones(1,bool))
        finite_after=matcher.match(image)
    assert actual.actual_device=="cuda:0" and actual.cpu_verified_subsets==0
    assert (actual.peak_x[0],actual.peak_y[0])==peak
    np.testing.assert_allclose(actual.score,[best],rtol=0,atol=1e-6)
    np.testing.assert_allclose(actual.cross[0],cross,rtol=0,atol=1e-6)
    assert score[0]==actual.cross[0,0]
    assert metadata["method"]=="dummy_nonfinite_propagation"
    assert metadata["affected_subsets"]==1 and metadata["masked_response_cells"]>0
    assert metadata["cpu_real_image_correlation"] is False
    assert current.tobytes()==before
    for name in ("peak_x","peak_y","score","cross","outside_max"):
        assert getattr(finite_before,name).tobytes()==getattr(finite_after,name).tobytes()


@GPU
@pytest.mark.parametrize("shape", [(23,23,21,21),(21,21,19,19),(21,22,21,20),(22,21,20,21)])
def test_small_nonfinite_correction_maps_match_opencv(shape):
    import cv2
    ph,pw,th,tw=shape
    patches=np.random.default_rng(174).normal(size=(4,ph,pw)).astype(np.float32)
    templates=np.ascontiguousarray(patches[:,:th,:tw])
    patches[0,ph//2,pw//2]=np.nan
    patches[1,ph//2,pw//2]=np.inf
    templates[2,th//2,tw//2]=np.nan
    templates[3,th//2,tw//2]=np.inf
    before=patches.tobytes(),templates.tobytes()
    expected=np.stack([cv2.matchTemplate(p,t,cv2.TM_CCOEFF_NORMED)
                       for p,t in zip(patches,templates)])
    actual=pc.correlate_patch_pairs(patches,templates)
    assert actual.tobytes()==expected.tobytes()
    assert not np.count_nonzero(expected)
    assert before==(patches.tobytes(),templates.tobytes())


@GPU
def test_masked_seeded_image_edges_and_bounded_multirow_chunks(monkeypatch):
    import cv2
    image=np.random.default_rng(175).normal(0,40,(160,160)).astype(np.float32)
    centers=np.array([[4,50],[80,80],[145,130]],np.float64)
    seeds=np.array([[0,0],[5,-4],[2,0]],np.float64)
    current=image.copy()
    current[50,8],current[76,86]=np.nan,np.inf
    expected=[]
    for (cx,cy),(sx,sy) in zip(centers.astype(int),seeds.astype(int)):
        x,y=cx+sx-16,cy+sy-16
        x0,y0,x1,y1=max(0,x),max(0,y),min(160,x+33),min(160,y+33)
        response=cv2.matchTemplate(current[y0:y1,x0:x1],image[cy-4:cy+5,cx-4:cx+5],cv2.TM_CCOEFF_NORMED)
        _,best,_,(px,py)=cv2.minMaxLoc(response)
        rh,rw=response.shape
        cross=response[[py,py,py,max(0,py-1),min(rh-1,py+1)],
                       [px,max(0,px-1),min(rw-1,px+1),px,px]]
        expected.append((px+x0-x,py+y0-y,best,cross))
    original=cv2.matchTemplate
    def dummy_only(p,t,method):
        assert method==cv2.TM_CCORR and np.all(t==1)
        assert np.all(p[np.isfinite(p)]==1)
        return original(p,t,method)
    monkeypatch.setattr(cv2,"matchTemplate",dummy_only)
    with fb.CupyFusedZNCCMatcher(image,centers,ZNCCGeometry(9,12),
            options=fb.FusedZNCCOptions(patch_workspace_bytes=1,track_outside_max=True)) as matcher:
        finite=matcher.match_seeded(image,seeds,np.ones(3,bool),full_domain=False)
        actual=matcher.match_seeded(current,seeds,np.ones(3,bool),full_domain=False)
        assert matcher._patch_workspace.shape[0]==1
        assert matcher.last_nonfinite_preprocessing["affected_subsets"]==2
        cells=np.array([[v[0],v[1]] for v in expected],np.int32)
        scores=matcher.score_seeded_positions(current,seeds,cells,np.ones(3,bool))
    for i,(px,py,best,cross) in enumerate(expected):
        assert (actual.peak_x[i],actual.peak_y[i])==(px,py)
        np.testing.assert_allclose(actual.cross[i],cross,rtol=0,atol=1e-6)
        assert abs(float(actual.score[i])-best)<=1e-6
        assert scores[i]==actual.cross[i,0]
    for name in ("peak_x","peak_y","score","cross","outside_max"):
        assert getattr(actual,name)[2].tobytes()==getattr(finite,name)[2].tobytes()
