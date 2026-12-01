# WHY: Compare class-prototype Gram matrices derived solely from the two classifier heads.
import numpy as np
S=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
s1=S["share_t1"].astype(int);s2=S["share_t2"].astype(int)
def gram(F):
    F=F-F.mean(axis=0)
    n=np.linalg.norm(F,axis=1)
    return (F@F.T)/np.outer(n,n)
G1=gram(S["t1_fc2_w"])
G1b=gram(S["t1_fc2_w"]@S["t1_fc1_w"])
G2=gram(S["t2_fc_w"][:,:96]+2*S["t2_fc_w"][:,96:])
for name,G in [("T1 final",G1),("T1 linear head product",G1b),("T2 combined pooling head",G2)]:
    idx=s1 if name.startswith("T1") else s2
    print(name,"\n",G[np.ix_(idx,idx)])
    print("unshared/shared", G[np.ix_([0,7],idx)])
i,j=np.triu_indices(8,1)
for G in [G1,G1b]:
    a=G[np.ix_(s1,s1)][i,j]; b=G2[np.ix_(s2,s2)][i,j]
    print("shared Gram off-diagonal correlation",np.corrcoef(a,b)[0,1])
np.savez("/work/class_geometry.npz",G1=G1,G1_product=G1b,G2=G2)
