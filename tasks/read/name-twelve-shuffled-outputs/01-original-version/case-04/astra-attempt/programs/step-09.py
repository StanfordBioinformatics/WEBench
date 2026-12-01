# WHY: Check local compilation support for a faster weight-only PRNG comparison.
import shutil, sys, numpy as np
print("C compiler:",shutil.which("gcc") or shutil.which("cc"))
print("Python:",sys.version.split()[0])
try:
    import subprocess
    print("subprocess import available")
except ImportError as e:
    print("subprocess unavailable:",str(e))
try:
    import ctypes
    print("ctypes import available")
except ImportError as e:
    print("ctypes unavailable:",str(e))
print("First-layer row kurtoses:",
      np.round(np.mean((W["conv1_w"].reshape(32,45)-
                       W["conv1_w"].reshape(32,45).mean(axis=1,keepdims=True))**4,axis=1)/
               np.std(W["conv1_w"].reshape(32,45),axis=1)**4,2))
