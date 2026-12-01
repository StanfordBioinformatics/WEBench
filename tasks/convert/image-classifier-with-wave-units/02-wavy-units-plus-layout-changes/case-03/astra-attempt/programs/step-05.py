# WHY: Analyze the closed-form Fourier representation, using no image examples or network runs.
import numpy as np, itertools
n=np.arange(1,16,2,dtype=float)
s=np.array(list(itertools.product([-1.,1.],repeat=8)))
slopes=s@(2/(np.pi*n))
i=np.argmin(abs(slopes-.5))
print("harmonics",n)
print("signs",s[i],"slope",slopes[i],"correction",.5-slopes[i])
print("normalized omitted-series bound",
      .25-(2/np.pi**2)*np.sum(1/n**2))
src=np.load("/work/source_arrays.npz")
for j in [1,2]:
    print("layer",j,"calibration radius",src[f"probe_abs_pre{j}"])
print("global first preactivation absolute bounds",
      np.abs(src["source_w1"]).sum((1,2,3))+np.abs(src["source_b1"]))
