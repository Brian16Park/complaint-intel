import sys
from pathlib import Path

import gensim
import numpy
import pandas
import scipy
import sklearn
import torch

REPO = Path(__file__).resolve().parents[1]   # the folder above scripts/, i.e. the repo

print(f"python        {sys.version.split()[0]}")
print(f"numpy         {numpy.__version__}")
print(f"pandas        {pandas.__version__}")
print(f"scikit-learn  {sklearn.__version__}")
print(f"scipy         {scipy.__version__}")
print(f"gensim        {gensim.__version__}")
print(f"torch         {torch.__version__}  (built for CUDA {torch.version.cuda})")

# Is this the project's own venv? sys.prefix is the folder of the Python that is running.
print("\nusing this project's .venv:", Path(sys.prefix).resolve() == (REPO / ".venv").resolve())

# Can PyTorch see the GPU?
if not torch.cuda.is_available():
    sys.exit("GPU: NOT available (a CPU-only PyTorch, or the driver can't be reached)")
print("GPU:", torch.cuda.get_device_name(0))

# Does it compute correctly? The same matrix multiplication on the GPU and the CPU must agree.
a = torch.randn(1024, 1024)
on_gpu = (a.cuda() @ a.cuda()).cpu()   # .cuda() copies to the GPU, .cpu() copies the answer back
on_cpu = a @ a
print("GPU answer matches CPU answer:", torch.allclose(on_gpu, on_cpu, rtol=1e-2, atol=1e-2))