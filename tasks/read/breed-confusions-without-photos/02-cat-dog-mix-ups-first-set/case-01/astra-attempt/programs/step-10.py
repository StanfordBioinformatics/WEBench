# WHY: Check whether the inferred partition and swap links persist under different weight-only head metrics.
import numpy as np, itertools
D=np.load("/work/weights_copy.npz")
A=D["fc2_w"]; A=A-A.mean(0)
B=D["fc1_w"]
U,s,VT=np.linalg.svd(B,full_matrices=False)
representations={
    "fc2":A,
    "fc2_fc1":A@B,
    "positive_out_fc1":np.maximum(A,0)@B,
    "fc1_singular_signal":(A@U)*np.sqrt(np.maximum(s*s-.7,0)),
    "fc1_positive_bias_subspace":(A*(D["fc1_b"]>0))@B,
    "fc1_negative_bias_subspace":(A*(D["fc1_b"]<=0))@B,
}
partitions=[]
for other in itertools.combinations(range(1,8),3):
    group=(0,)+other
    z=-np.ones(8);z[list(group)]=1
    partitions.append((group,z))
for name,V in representations.items():
    V=V-V.mean(0)
    G=V@V.T
    C=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    ranked=sorted([(float(z@C@z),g) for g,z in partitions],reverse=True)
    z=np.array([1,-1,1,-1,-1,-1,1,1],float)
    axis=z@V;axis/=np.linalg.norm(axis)
    R=V-np.outer(V@axis,axis)
    H=R@R.T
    H/=np.sqrt(np.outer(np.diag(H),np.diag(H)))
    pair_a=(H[0,4]+H[5,7])/2
    pair_b=(H[0,5]+H[4,7])/2
    print(name)
    print("  best partitions",[(g,round(v,3)) for v,g in ranked[:3]])
    print("  residual mean links: proposed swaps",round(pair_a,3),
          "alternative swaps",round(pair_b,3),
          "four-cycle",round((pair_a+pair_b)/2,3))
