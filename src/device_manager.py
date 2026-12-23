"""
Hardware Device, GPU Acceleration and Inference Verification Manager.

Provides:
- Deep PyTorch CUDA runtime inspection and environment verification.
- Python executable and package version auditing.
- Memory allocation tracking (allocated, reserved, peak VRAM).
- Model-level device verification (confirms whether weights reside in GPU memory).
- Standardized device resolution for Ultralytics YOLO (integer 0 for GPU, "cpu" for CPU).
"""

from dataclasses import dataclass
from typing import Optional, Union, Dict, Any
import os
import sys
import torch


@dataclass
class DeviceInfo:
    """Detailed hardware, driver, and compute device diagnostics."""
    python_executable: str
    torch_version: str
    cuda_build_version: Optional[str]
    is_cuda_available: bool
    device_count: int
    selected_device_str: str          # "cuda:0" or "cpu"
    ultralytics_device: Union[int, str] # 0 or "cpu"
    device_name: str
    total_vram_gb: Optional[float]
    status_summary: str
    diagnostic_details: str
    recommended_fix: Optional[str] = None

    @property
    def pytorch_device(self) -> str:
        return self.selected_device_str

    @property
    def is_expected_interpreter(self) -> bool:
        expected = r"C:\Users\Charan\SEM_FILES\torch\Scripts\python.exe".lower()
        return self.python_executable.lower() == expected

    def to_dict(self) -> Dict[str, Any]:
        return {
            "python_executable": self.python_executable,
            "is_expected_interpreter": self.is_expected_interpreter,
            "torch_version": self.torch_version,
            "cuda_build_version": self.cuda_build_version,
            "is_cuda_available": self.is_cuda_available,
            "device_count": self.device_count,
            "selected_device_str": self.selected_device_str,
            "pytorch_device": self.pytorch_device,
            "ultralytics_device": str(self.ultralytics_device),
            "device_name": self.device_name,
            "total_vram_gb": self.total_vram_gb,
            "status_summary": self.status_summary,
            "diagnostic_details": self.diagnostic_details,
            "recommended_fix": self.recommended_fix
        }


class DeviceManager:
    """
    Manages hardware detection, device queries, and GPU verification.
    """

    @classmethod
    def get_device_info(cls, force_refresh: bool = True) -> DeviceInfo:
        """
        Inspects the active Python environment and PyTorch CUDA subsystem live.
        """

        py_exe = sys.executable
        torch_ver = str(torch.__version__)
        cuda_build = getattr(torch.version, "cuda", None)

        # Case 1: PyTorch build is CPU-only
        if cuda_build is None or "+cpu" in torch_ver.lower():
            info = DeviceInfo(
                python_executable=py_exe,
                torch_version=torch_ver,
                cuda_build_version=None,
                is_cuda_available=False,
                device_count=0,
                selected_device_str="cpu",
                ultralytics_device="cpu",
                device_name="CPU",
                total_vram_gb=None,
                status_summary="CPU Mode (PyTorch CPU Build)",
                diagnostic_details=(
                    f"PyTorch {torch_ver} is a CPU-only build without CUDA bindings. "
                    "Running 'pip install -r requirements.txt' from standard PyPI installs the CPU wheel on Windows."
                ),
                recommended_fix=(
                    "pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 "
                    "--extra-index-url https://download.pytorch.org/whl/cu121"
                )
            )
            return info

        # Case 2: PyTorch has CUDA support compiled in; verify runtime driver
        init_error = None
        try:
            torch.cuda.init()
        except Exception as e:
            init_error = str(e)

        cuda_ok = False
        device_count = 0
        try:
            cuda_ok = torch.cuda.is_available()
            device_count = torch.cuda.device_count()
        except Exception as e:
            if not init_error:
                init_error = str(e)

        if cuda_ok and device_count > 0:
            try:
                dev_idx = 0
                name = torch.cuda.get_device_name(dev_idx)
                props = torch.cuda.get_device_properties(dev_idx)
                vram_gb = round(props.total_memory / (1024**3), 2)

                info = DeviceInfo(
                    python_executable=py_exe,
                    torch_version=torch_ver,
                    cuda_build_version=cuda_build,
                    is_cuda_available=True,
                    device_count=device_count,
                    selected_device_str=f"cuda:{dev_idx}",
                    ultralytics_device=dev_idx,  # Integer 0 for Ultralytics YOLO
                    device_name=name,
                    total_vram_gb=vram_gb,
                    status_summary=f"GPU Active ({name})",
                    diagnostic_details=(
                        f"NVIDIA GPU active: {name} ({vram_gb} GB VRAM). "
                        f"PyTorch {torch_ver} linked with CUDA {cuda_build}."
                    )
                )
                return info
            except Exception as e:
                init_error = f"Device query exception: {e}"

        # Case 3: CUDA compiled into PyTorch, but driver / runtime failed
        reasons = []
        if init_error:
            reasons.append(f"Initialization exception: {init_error}")
        if device_count == 0:
            reasons.append("0 NVIDIA devices detected by OS driver (verify GPU is not in D3 power-saving sleep).")
        else:
            reasons.append(f"Device count is {device_count}, but torch.cuda.is_available() returned False.")

        diag = " | ".join(reasons)
        info = DeviceInfo(
            python_executable=py_exe,
            torch_version=torch_ver,
            cuda_build_version=cuda_build,
            is_cuda_available=False,
            device_count=device_count,
            selected_device_str="cpu",
            ultralytics_device="cpu",
            device_name="CPU",
            total_vram_gb=None,
            status_summary="CPU Fallback (GPU Unavailable)",
            diagnostic_details=f"GPU unavailable: {diag}",
            recommended_fix="Verify NVIDIA driver is active and rerun PowerShell with administrator privileges."
        )
        return info

    @classmethod
    def get_memory_stats(cls) -> Dict[str, Any]:
        """
        Returns real-time GPU VRAM allocation statistics.
        Returns empty stats if CUDA is not available.
        """
        if not torch.cuda.is_available():
            return {
                "is_cuda": False,
                "allocated_mb": 0.0,
                "reserved_mb": 0.0,
                "max_allocated_mb": 0.0
            }

        try:
            dev_idx = 0
            allocated_mb = round(torch.cuda.memory_allocated(dev_idx) / (1024**2), 1)
            reserved_mb = round(torch.cuda.memory_reserved(dev_idx) / (1024**2), 1)
            max_alloc_mb = round(torch.cuda.max_memory_allocated(dev_idx) / (1024**2), 1)

            return {
                "is_cuda": True,
                "device_name": torch.cuda.get_device_name(dev_idx),
                "allocated_mb": allocated_mb,
                "reserved_mb": reserved_mb,
                "max_allocated_mb": max_alloc_mb
            }
        except Exception:
            return {"is_cuda": True, "error": "Could not query memory stats"}

    @classmethod
    def verify_model_device(cls, model_instance) -> str:
        """
        Determines the actual hardware device where the YOLO model resides.
        Does not guess; inspects the model's actual parameter tensor device.
        """
        try:
            if hasattr(model_instance, "model") and model_instance.model is not None:
                first_param = next(model_instance.model.parameters(), None)
                if first_param is not None:
                    if first_param.is_cuda:
                        dev_idx = first_param.get_device()
                        return f"CUDA:{dev_idx} ({torch.cuda.get_device_name(dev_idx)})"
                    return "CPU"
            # Fallback to model.device property if available
            if hasattr(model_instance, "device"):
                return str(model_instance.device).upper()
        except Exception:
            pass
        return "Unknown"

    @classmethod
    def resolve_ultralytics_device(cls, selected_option: str) -> Union[int, str]:
        """
        Maps a user-selected dropdown string to a valid Ultralytics device argument.
        - "GPU (CUDA)" -> 0
        - "CPU" -> "cpu"
        - "Auto" -> 0 if CUDA is available else "cpu"
        """
        info = cls.get_device_info()
        option_lower = selected_option.lower()

        if "gpu" in option_lower or "cuda" in option_lower or "force" in option_lower:
            return 0 if info.is_cuda_available else "cpu"
        elif "cpu" in option_lower:
            return "cpu"
        else:
            return 0 if info.is_cuda_available else "cpu"
