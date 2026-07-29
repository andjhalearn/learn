"""Shared helpers for the ml-learning practice repo.

Installed with `pip install -e ml/` so that scripts living in hyphenated
folders (which cannot be Python packages) can still `import mllib`.
"""

import warnings

from mllib.paths import ARTIFACTS_DIR, DATA_DIR, ML_ROOT, REPO_ROOT

# ---------------------------------------------------------------------------
# NumPy 2.0 on Apple silicon (Accelerate BLAS) raises spurious floating-point
# warnings from `matmul` for certain matrix shapes -- the results are finite
# and correct, only the FPE status flags are wrong. Reproduce it with:
#
#     A = np.random.default_rng(0).normal(0, 1, (140, 16))
#     A @ np.random.default_rng(0).normal(0, 1, 16)   # warns, result is fine
#
# It is fixed in NumPy >= 2.1, which needs Python >= 3.10. Until this repo
# moves off Python 3.9, filter exactly this message and nothing else -- a real
# overflow anywhere outside matmul still surfaces normally.
# ---------------------------------------------------------------------------
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

__all__ = ["ARTIFACTS_DIR", "DATA_DIR", "ML_ROOT", "REPO_ROOT"]
