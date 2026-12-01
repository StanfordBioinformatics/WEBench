# WHY: Identify common repair directions and compare candidate changes with the fault's merge groups.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=150)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
def cosine_table(Z):
    Z=Z.reshape(10,-1)
    return Z@Z.T/np.outer(np.linalg.norm(Z,axis=1),np.linalg.norm(Z,axis=1))
print("fc1 row-mean edit cosines\n",cosine_table(D1[:,:,:128].mean(2)))
print("fc1 centered-edit cosines\n",cosine_table(D1[:,:,:128]-D1[:,:,:128].mean(2)[:,:,None]))
print("fc2 weight edit cosines\n",cosine_table(D2[:,:,:128]))
print("fc1 bias edit cosines (zeros for no edit)")
Z=D1[:,:,-1]; norms=np.linalg.norm(Z,axis=1)
print((Z@Z.T)/np.maximum(np.outer(norms,norms),1e-20))
print("Source group mean row coefficients")
sinks=[4,11,6];groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for j in range(-1,10):
    N=B if j==-1 else B+D2[j]
    gaps=[]
    for g,s in zip(groups,sinks):
        gaps.append(N[s,:128].mean()-np.mean(N[[k for k in g if k!=s],:128]))
    print(j, "sink/non-sink row-mean gaps",gaps)
# Compare singular directions for the three distinct nontrivial repair families.
for j in [0,3,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    if v[0,:128].mean()<0:
        v[0]*=-1;u[:,0]*=-1
    print("candidate",j,"top right vector stats: min/max/mean/std/bias",
          v[0,:128].min(),v[0,:128].max(),v[0,:128].mean(),v[0,:128].std(),v[0,-1])
    print("top right vector first 24",v[0,:24])
