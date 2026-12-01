# WHY: Check tensor traces and raw parameter ranges; these are weight-only diagnostics.
import numpy as np,sys
sys.path.insert(0,"/work")
from tensor_compress import coefficients
D=np.load("/work/objective.npz"); Z=np.load("/work/final_decomposition.npz")
G=np.load("/work/geometry.npz"); W=np.load("/work/weights.npz")
a,_=coefficients(D["t"]); c,_=coefficients(Z["t"])
for order in [1,2,4,6,8]:
    old=D["H"]@a[order-1]
    new=Z["B"]@c[order-1]
    delta=old-new
    print("order",order,"coefficient-sum norm",np.linalg.norm(old),
          "residual norm",np.linalg.norm(delta),
          "weighted squared residual",delta@D["M"]@delta)
Anew=Z["Pmix"]@G["Q"]
bnew=Z["Pmix"]@G["qb"]+Z["t"]
Fnew=Z["B"]
fbnew=np.asarray(W["fc1_b"],float)+Z["bias"]
for name,arr in [("conv6_w",Anew),("conv6_b",bnew),("fc1_w",Fnew),("fc1_b",fbnew)]:
    print(name,"range",arr.min(),arr.max(),"norm",np.linalg.norm(arr))
