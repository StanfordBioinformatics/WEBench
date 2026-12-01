# WHY: Compare observed margins with head-only geometric capacities computed solely from weights.
import numpy as np
from scipy.optimize import linprog
z=np.load("/work/weights.npz")
r=np.load("/work/all_results.npz")
c=z["fc2_w"]
caps=[]
for j in range(16):
    other=np.delete(np.arange(16),j)
    A=np.c_[c[other]-c[j],np.ones(15)]
    sol=linprog(np.r_[np.zeros(128),-1.],A_ub=A,b_ub=np.zeros(15),
                A_eq=np.r_[np.ones(128),0.][None,:],b_eq=[1.],
                bounds=[(0,None)]*128+[(None,None)],method="highs")
    caps.append(-sol.fun)
caps=np.array(caps)
out=np.concatenate([r[k].reshape(-1,16) for k in ["portrait","body","texture"]])
marg=np.stack([out[:,j]-np.max(np.delete(out,j,axis=1),axis=1) for j in range(16)],axis=1)
print("unit: head capacity; max observed margin; wins by margin >0, >1, >2, >3")
for j in range(16):
    print(j,round(float(caps[j]),4),round(float(marg[:,j].max()),3),
          [int(np.sum(marg[:,j]>q)) for q in [0,1,2,3]])
print("Top-5 mean margins:",np.round(np.sort(marg,axis=0)[-5:].mean(0),3))
print("Max margins normalized by head capacity:",
      np.round(marg.max(0)/caps,2))
