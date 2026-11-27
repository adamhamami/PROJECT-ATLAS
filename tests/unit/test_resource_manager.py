import pytest

from atlas.observability.resource_manager import GPUJobManager, ResourceBusyError


def test_gpu_job_manager_releases_slot_after_completion() -> None:
    manager = GPUJobManager()
    with manager.acquire("first"):
        with pytest.raises(ResourceBusyError):
            with manager.acquire("second", timeout_seconds=0.01):
                pass
    with manager.acquire("third", timeout_seconds=0.01):
        assert True
