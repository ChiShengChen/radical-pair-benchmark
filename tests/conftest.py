"""Cap BLAS threads before numpy is imported: on a many-core machine uncapped OpenBLAS
oversubscribes and a 256x256 Schur decomposition takes 10 s instead of 0.05 s."""
import os

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "4")
