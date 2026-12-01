# WHY: Estimate centering constants from folded weight and bias tensors only.
# No input examples or network behavior enter this calculation.
import numpy as np
from scipy.optimize import least_squares
s=np.load("/work/source_arrays.npz")
Q=s["conv1_w"].sum(axis=(2,3))
b=s["conv1_b"]
# Folded-bias model: b_i = common_offset - Q_i @ reference_input_center.
A=np.column_stack((-Q,np.ones(32)))
plain=np.linalg.lstsq(A,b,rcond=None)[0]
robust=least_squares(lambda t:A@t-b,plain,loss="soft_l1",f_scale=.10,
                     max_nfev=1000).x
for label,t in (("ordinary weight least squares",plain),("robust weight least squares",robust)):
    print(label)
    print("standardized reference center",t[:3])
    print("RGB reference center",.5+.25*t[:3])
    print("common folded offset",t[3])
    print("weight residual RMS",np.sqrt(np.mean((A@t-b)**2)))
    print("residual range",(A@t-b).min(),(A@t-b).max())
np.savez("/work/centering_design.npz",center=robust[:3],ordinary_center=plain[:3],
         common_offset=robust[3])
