# WHY: Compare outputs returned by EXECUTE, solely to measure the fixed algebraic construction.
import numpy as np
a=np.load("/work/pass_1.npz")
print("Result keys:",a.files)
s=a["source__outputs"]
g=a["answer__outputs"]
e=np.abs(g-s)
print("Maximum absolute error:",e.max())
print("Maxima per output:",e.max(axis=(0,1)))
print("Maxima per sequence:",e.max(axis=(1,2)))
print("RMS error:",np.sqrt(np.mean((g-s)**2)))
print("Steps above 1e-4:",np.count_nonzero(np.any(e>1e-4,axis=2)))
print("Largest-error index:",np.unravel_index(np.argmax(e),e.shape))
