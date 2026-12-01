# WHY: Inspect weight-only reconstruction residuals and the structure of the least recoverable filters.
import numpy as np
z=np.load("/work/source_arrays.npz")
a=np.load("/work/inverse_analysis.npz")
c=np.load("/work/candidate_moment.npz")
K=z["conv1_w"]
G=c["conv1_w"]
Q=a["Q"]
P=a["P"]
C=a["Csource"]
targ=np.einsum("oi,ij,oj->o",K.reshape(32,-1),C,K.reshape(32,-1))
cross=np.einsum("oi,ij,oj->o",G.reshape(32,-1),P,K.reshape(32,-1))
est=np.einsum("oi,ij,oj->o",G.reshape(32,-1),Q,G.reshape(32,-1))
v2=(z["conv2_w"]**2).sum((0,2,3))
print("id target_metric_norm, relative_residual, downstream_column_norm")
for i in range(32):
    print(i,round(float(targ[i]**.5),3),
          round(float((targ[i]+est[i]-2*cross[i])/targ[i]),3),
          round(float(v2[i]**.5),3))
for i in [0,25,1,3]:
    print("filter",i,"bias",z["conv1_b"][i])
    print(np.round(K[i],3))
    print("RGB-summed spatial filter:",np.round(K[i].sum(0),3))
    print("compensated RGB-summed filter:",np.round(G[i].sum(0),3))
print("DC effective linear response vs original DC")
DC=G.sum((2,3)) @ np.diag(a["H"][:,1]) @ a["A"]
orig=K.sum((2,3))
print(np.round(np.c_[orig,DC],3))
