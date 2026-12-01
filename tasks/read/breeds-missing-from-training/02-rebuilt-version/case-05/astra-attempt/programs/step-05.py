# WHY: Test the robustness of a weight-to-bias regression, using only supplied weights and known convolution geometry.
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(precision=5,suppress=True)
w=np.asarray(W["conv1_w"])
b=np.asarray(W["conv1_b"])
fy=np.array([31/32,1,1])
fx=np.array([31/32,31/32,1,1,31/32])
s=(w*fy[None,None,:,None]*fx[None,None,None,:]).sum(axis=(2,3))
norm=np.linalg.norm(w.reshape(32,-1),axis=1)
for name,extra in [
    ("constant offset",np.ones((32,1))),
    ("offset and kernel norm",np.column_stack([np.ones(32),norm])),
]:
    a=np.column_stack([extra,s])
    c=np.linalg.lstsq(a,b,rcond=None)[0]
    robust=least_squares(lambda t:a@t-b,c,loss="soft_l1",f_scale=.035).x
    for method,t in [("OLS",c),("robust",robust)]:
        mu=-t[-3:]
        print(name,method,
              "conditional RGB mean in pixel/255 units",.5+.25*mu,
              "weight-bias residual RMS",np.sqrt(np.mean((a@t-b)**2)))
print("These conditional means assume the folded BN offsets follow the stated nuisance model; they are not recovered data statistics.")
