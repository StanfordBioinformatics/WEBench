# WHY: Examine neuron-wise weight statistics to estimate the structure of monotone output-layer damage.
import numpy as np
z=np.load("/work/source_weights.npz")
A=z["fc1_w"]; b=z["fc1_b"]; B=z["fc2_w"]
np.set_printoptions(precision=3,suppress=True,linewidth=220)
groups=[[0,4,7],[5,6,11],[1,9],[2,3,8,10]]
for name,order in [("rowmean",np.argsort(A.mean(1))),("rownorm",np.argsort(np.linalg.norm(A,axis=1)))]:
    print("SORTED BY",name)
    for chunk in np.array_split(order,8):
        print("n",len(chunk),"fc1 mean",A[chunk].mean(),"norm",np.linalg.norm(A[chunk],axis=1).mean(),"bias",b[chunk].mean(),
              "fc2 groups",[np.round(B[g][:,chunk].mean(),4) for g in groups],
              "fc2 rms",np.sqrt(np.mean(B[:,chunk]**2)))
print("unit: fc1 sum, norm, bias; fc2 weights")
for i in np.argsort(A.sum(1)):
    print(i,np.round([A[i].sum(),np.linalg.norm(A[i]),b[i]],3),B[:,i])
