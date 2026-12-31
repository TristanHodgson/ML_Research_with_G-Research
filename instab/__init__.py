import os

# cuBLAS needs a fixed workspace to be deterministic, and reads this when CUDA starts: set it before torch is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
