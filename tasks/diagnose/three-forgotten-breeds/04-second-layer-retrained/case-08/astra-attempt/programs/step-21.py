# WHY: Analyze class-vector geometry and weight norms, without using inputs or fitting to EXECUTE data.
import numpy as np
from scipy.optimize import linprog
z=np.load("/work/weights.npz")
c=z["fc2_w"]
cc=c-c.mean(0)
u=cc/np.linalg.norm(cc,axis=1,keepdims=True)
sim=u@u.T
print("class: fc2 norm, fc2 mean, head bias, positive fraction, nearest cosine neighbours")
for j in range(16):
    order=np.argsort(-sim[j])
    print(j,np.round([np.linalg.norm(c[j]),c[j].mean(),z["fc2_b"][j],np.mean(c[j]>0)],4),
          [(int(k),round(float(sim[j,k]),3)) for k in order[1:5]])
# Bounds over the nonnegative, unit-L1 abstract head-feature domain.
# This is a weight-domain LP, not evaluation at a chosen network input.
print("Head-only maximum margins over nonnegative unit-L1 h:")
for j in range(16):
    others=np.delete(np.arange(16),j)
    A=np.c_[c[others]-c[j],np.ones(15)]
    b=z["fc2_b"][j]-z["fc2_b"][others]
    obj=np.r_[np.zeros(128),-1.]
    eq=np.r_[np.ones(128),0.][None,:]
    r=linprog(obj,A_ub=A,b_ub=b,A_eq=eq,b_eq=[1.],
              bounds=[(0,None)]*128+[(None,None)],method="highs")
    print(j,round(float(-r.fun),5))
