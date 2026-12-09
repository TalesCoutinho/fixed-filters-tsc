import os
import glob
import ctypes

def setup_gpu():
    """
    Preloads NVIDIA CUDA/cuDNN shared libraries from the virtual environment
    so that TensorFlow can bind to the GPU on Linux systems.
    """
    try:
        venv_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        nv_dir = os.path.join(venv_root, 'venv', 'lib', 'python3.12', 'site-packages', 'nvidia')
        if os.path.exists(nv_dir):
            so_files = glob.glob(os.path.join(nv_dir, '*/lib/*.so*'))
            for so in sorted(so_files):
                try:
                    ctypes.CDLL(so, mode=ctypes.RTLD_GLOBAL)
                except Exception:
                    pass
    except Exception as e:
        print(f"Warning during GPU setup: {e}")

setup_gpu()
