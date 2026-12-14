"""USS: User-Specificity Score experiment."""

import os

# MLX runs float32 matmuls in TF32 by default on GPUs with neural accelerators (Apple M5): about
# 8e-4 relative error instead of ~1e-6, so "fp32" scores would change with batch shape. We want
# fp32 to mean fp32. Set MLX_ENABLE_TF32=1 yourself to opt back in. Must run before MLX is used.
os.environ.setdefault("MLX_ENABLE_TF32", "0")
