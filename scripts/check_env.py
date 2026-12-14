"""Install check: native arm64 Python, package versions, MLX on the GPU, PyTorch MPS, a matmul on each.

    uv run python scripts/check_env.py
"""

import platform
import sys

import mlx.core as mx
import torch

from uss.utils import RunLog, load_config, package_versions


def main():
    cfg = load_config()
    with RunLog("check_env", cfg) as run:
        info = {"machine": platform.machine(), "python": sys.version.split()[0],
                "packages": package_versions(), "mlx": mx.__version__,
                "mlx_default_device": str(mx.default_device()),
                "torch_mps_available": torch.backends.mps.is_available()}
        if info["machine"] != "arm64":
            run.save_json("env.json", info)
            sys.exit("Python is not native arm64 (Rosetta?): MLX will not work. Stop.")

        a = mx.random.normal((512, 512))
        mlx_ok = bool(mx.all(mx.isfinite(a @ a)).item())
        x = torch.randn(512, 512, device="mps")
        torch_ok = bool(torch.isfinite(x @ x).all().item())
        info.update(mlx_gpu=mx.default_device() == mx.gpu, mlx_matmul_ok=mlx_ok, torch_mps_matmul_ok=torch_ok)
        run.save_json("env.json", info)
        for k, v in info.items():
            print(f"{k:22s} {v}")
        if not (info["mlx_gpu"] and mlx_ok and info["torch_mps_available"] and torch_ok):
            sys.exit("environment check FAILED")
        print("environment check OK")


if __name__ == "__main__":
    main()
