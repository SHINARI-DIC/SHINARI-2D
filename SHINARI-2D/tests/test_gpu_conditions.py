"""Ordered GPU eligibility conditions; GPU hardware is not required."""
from pathlib import Path
import sys
import numpy as np
import pytest
from src.core.dic_engine import DICParameters
from src.core import gpu_execution as ge
from src.gpu import provider


def _params(**kwargs):
    values = dict(method="TplMatch", subset_size=21, step_size=10, search_range=12, subpixel_method="parabola")
    values.update(kwargs)
    p = DICParameters(**values)
    p.extra["gpu_execution"] = dict(schema_version=1, mode="auto", numerical_mode="fast", fused_threads=512)
    return p


def _keys(p=None, dtype=np.uint8, count=500):
    return [key for key, _ in ge._unsupported_setting_reasons(p or _params(), np.zeros((64,64), dtype), count)]


@pytest.mark.parametrize("S,R,expected", [(17,50,64112),(21,12,18064),(21,30,36208),(9,45,47728),(9,70,97328),(21,63,96400),(101,5,98288),(105,1,98096),(9,71,99728),(21,64,98768),(107,1,101520)])
def test_shared_memory_bytes(S,R,expected):
    assert ge.gpu_shared_memory_bytes(S,R) == expected


@pytest.mark.parametrize("S,expected", zip([9,11,15,17,21,23,31,41,51,61,81,101,105,107],[70,69,67,66,63,62,57,51,45,38,22,5,1,-1]))
def test_max_search_range(S,expected):
    assert ge.gpu_max_search_range(S) == expected


@pytest.mark.parametrize("S,R,expected", [(9,70,[]),(21,63,[]),(101,5,[]),(105,1,[]),(9,71,[]),(21,64,[]),(107,1,[])])
def test_geometry_boundaries(S,R,expected):
    assert _keys(_params(subset_size=S,search_range=R)) == expected


def test_every_gui_geometry_is_classified(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"src/gpu_worker"))
    from shinari_gpu_zncc.execution import fused_shared_bytes
    from shinari_gpu_zncc.contracts import ZNCCGeometry
    actual=set(); expected=set()
    p=_params()
    for S in range(9,202,2):
        for R in range(1,501):
            p.subset_size=S; p.search_range=R
            if not _keys(p): actual.add((S,R))
            expected.add((S,R))
    assert len(actual)==97*500
    assert actual==expected


def test_author_settings_have_no_setting_reason():
    p=_params(subset_size=9,search_range=45,step_size=5,subpixel_method="icgn",icgn_interp="bspline5")
    assert ge._unsupported_setting_reasons(p,np.zeros((800,1280),np.float32),500)==[]


def test_gui_default_geometry_has_no_setting_reason():
    assert _keys(_params(search_range=30))==[]


@pytest.mark.parametrize("dtype,expected",[(np.uint8,[]),(np.uint16,[]),(np.float32,[]),(np.float64,[]),(np.int16,["input_dtype"])])
def test_input_dtypes(dtype,expected):
    assert _keys(dtype=dtype)==expected


@pytest.mark.parametrize("threads",[128,256,1024,"x",True])
def test_fused_threads_setting_is_ignored(threads):
    p=_params();p.extra["gpu_execution"]["fused_threads"]=threads
    assert _keys(p)==[]
    assert ge.plan_gpu_execution(p,np.zeros((64,64),np.uint8),None,500,mode="cpu").fused_threads==512


@pytest.mark.parametrize("field,value,ok",[("icgn_max_iter",v,v in (1,1000) and type(v) is int) for v in (1,1000,0,1001,True,2.5)]+[("icgn_conv_tol",v,ok) for v,ok in [(0.001,True),(1.0,True),(0,False),(-1,False),(float("inf"),False)]]+[("icgn_reject_zncc",v,ok) for v,ok in [(-1,True),(1,True),(1.5,False),(float("nan"),False)]]+[("icgn_seed_retry_max_dev",0,True),("icgn_seed_retry_max_dev",-0.1,False)])
def test_icgn_value_ranges(field,value,ok):
    p=_params(subpixel_method="icgn",icgn_interp="bspline3")
    setattr(p,field,value)
    assert _keys(p)==([] if ok else ["setting_icgn_values"])


def test_icgn_fallback_and_interp():
    p=_params(subpixel_method="icgn",icgn_interp="bspline3",icgn_fallback="parabola")
    assert _keys(p)==[]
    p.icgn_fallback="nan";p.icgn_interp="lanczos"
    assert _keys(p)==["setting_icgn_interp"]


def test_strain_source_is_not_a_reason():
    assert _keys(_params(strain_source="icgn_affine"))==[]


def test_reasons_keep_the_documented_order():
    p=_params(method="muDIC",update_reference=True,search_range=64)
    assert _keys(p,np.float64,0)==["setting_method","setting_subpixel","no_frames"]


def test_provider_uses_the_same_rules():
    provider._require_supported(_params(subset_size=9,search_range=45),numerical_mode="fast",fused_threads=512)
    provider._require_supported(_params(search_range=64),numerical_mode="fast",fused_threads=512)
    with pytest.raises(ValueError,match="fused_threads must be 512"):
        provider._require_supported(_params(),numerical_mode="fast",fused_threads=256)
    provider._require_supported(_params(strain_source="icgn_affine"),numerical_mode="fast",fused_threads=512)
    p=_params(subpixel_method="icgn",icgn_interp="bspline3");p.icgn_max_iter=1001
    with pytest.raises(ValueError,match=r"within \[1, 1000\]"):
        provider._require_supported(p,numerical_mode="fast",fused_threads=512)
    assert not hasattr(provider,"QUALIFIED_GEOMETRIES")


def test_batch_preview_reads_the_first_frame_with_a_custom_reference(app,monkeypatch,tmp_path):
    from src.gui.batch_panel import BatchJob,BatchAnalysisThread
    from src.core.reference_builder import ReferenceFrameConfig
    folder=tmp_path/"frames";folder.mkdir()
    class Loader:
        def get_frame(self,index): return np.zeros((1024,1024),np.uint8)
        def close(self): pass
    monkeypatch.setattr("src.gui.batch_panel.ImageLoader.from_folder",lambda *a,**k:Loader())
    monkeypatch.setattr(ge,"_runtime_candidates",lambda project_root:[Path(sys.executable)])
    monkeypatch.setattr(ge,"probe_gpu_runtime",lambda *a,**k:ge.GPUPreflightStatus(True,"ok",runtime_python="python.exe"))
    original=ge.plan_gpu_execution;seen=[]
    def capture(params,reference,*a,**k):
        seen.append((reference.dtype,reference.shape))
        return original(params,reference,*a,**k)
    monkeypatch.setattr(ge,"plan_gpu_execution",capture)
    job=BatchJob(folder,30.0,0,200,1,200)
    worker=BatchAnalysisThread([job],_params(search_range=30),tmp_path/"out",ref_config=ReferenceFrameConfig(enabled=True))
    try:
        assert worker._resolve_execution_schedule().backend=="gpu"
        assert seen==[(np.dtype("float32"),(1024,1024))]
    finally:
        worker.deleteLater()
