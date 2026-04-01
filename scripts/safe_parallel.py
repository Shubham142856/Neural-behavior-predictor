"""
Safe Parallel Computing Configuration
Prevents joblib/loky WMIC errors on Windows with Python 3.13+
"""

import os
import sys


def setup_safe_parallel():
    """
    Setup environment for safe parallel computing on Windows.
    Must be called BEFORE importing sklearn, joblib, or sentence-transformers.
    """
    # Prevent joblib from calling WMIC on Windows
    os.environ["LOKY_MAX_CPU_COUNT"] = "4"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    
    # Suppress joblib warnings
    import warnings
    warnings.filterwarnings('ignore', category=UserWarning, module='joblib')
    
    print("✓ Safe parallel computing initialized (Windows-compatible)")


if __name__ == "__main__":
    setup_safe_parallel()
    print("✓ Parallel environment configured")
