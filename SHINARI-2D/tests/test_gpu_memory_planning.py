"""Worker planning must reach the bounded global CUDA memory routes."""
import pytest

from src.gpu_worker.shinari_gpu_zncc.capability import CapabilityReport
from src.gpu_worker.shinari_gpu_zncc.contracts import ZNCCGeometry
from src.gpu_worker.shinari_gpu_zncc.errors import ZNCCCapacityError
from src.gpu_worker.shinari_gpu_zncc.execution import fused_shared_bytes, plan_execution


CAPABILITY = CapabilityReport(True, "available", "fixture", "test", "test")


@pytest.mark.parametrize("subset,search", [(41,64),(151,1),(201,500)])
@pytest.mark.parametrize("mode", ["accelerated","auto"])
def test_large_geometry_reaches_cuda_global_storage(subset,search,mode):
    geometry=ZNCCGeometry(subset,search)
    assert fused_shared_bytes(geometry,512)>96*1024
    result=plan_execution(mode,CAPABILITY,subset_count=256,geometry=geometry,
        input_dtype="float32",fused_threads=512,frame_count=32,fused_kernel_cached=True)
    assert result.selected_backend=="cuda-fused"


def test_too_small_reduction_capacity_still_fails_without_cpu_fallback():
    with pytest.raises(ZNCCCapacityError,match="reduction"):
        plan_execution("accelerated",CAPABILITY,subset_count=1,
            geometry=ZNCCGeometry(151,1),input_dtype="float32",fused_threads=512,
            conservative_shared_limit=512*16+7)
