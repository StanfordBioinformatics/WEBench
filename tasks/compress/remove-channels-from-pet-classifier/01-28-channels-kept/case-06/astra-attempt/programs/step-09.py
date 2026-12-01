# WHY: Verify the multi-metric weight objective after correcting the module import path.
import sys
sys.path.insert(0,"/work")
import numpy as np
from multi_tensor import MultiTensorFactor
P=np.load("/work/tensor_setup.npz")
M=np.load("/work/multi_setup.npz")
L=np.load("/work/downstream_metric.npz")["L"]
tf=MultiTensorFactor(M["Xs"],M["Bs"],L@P["D"],P["t"],M["masses"])
z=np.load("/work/tensor_downstream.npz")["z"]
val,gr=tf.evaluate(z)
for i in [12,517,2095,3584,3590,3609]:
    ep=1e-5;zp=z.copy();zm=z.copy();zp[i]+=ep;zm[i]-=ep
    num=(tf.evaluate(zp)[0]-tf.evaluate(zm)[0])/(2*ep)
    print("derivative",i,gr[i],num)
_,_,_,_,d=tf.evaluate(z,True)
print("Initial multimetric objective fraction",val/d["base"])
print("Candidate norm ranges in the three metrics",
      [(v.min(),np.median(v),v.max()) for v in d["local_norms"]])
