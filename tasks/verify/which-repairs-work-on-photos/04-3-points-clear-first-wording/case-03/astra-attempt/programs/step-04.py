# WHY: Compare scale-normalized head weights and class-contrast weight products, and decompose group-level edits.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ["A1","A2","D1","D2"]]
B1=np.concatenate([A1[None],A1+D1])
B2=np.concatenate([A2[None],A2+D2])
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
P=np.zeros((12,12))
for g in groups:
    P[np.ix_(g,g)]=1/4
Q=np.eye(12)-P
C=np.eye(12)-np.ones((12,12))/12
print("Names: source, 0..9")
# Normalize the incoming affine row and transfer the positive scale to outgoing weights.
n=np.linalg.norm(B1,axis=2)
N1=B1/n[:,:,None]
N2=B2[:,:,:-1]*n[:,None,:]
for typ,M in [("normalized first layer",N1),
              ("rescaled centered second layer",np.einsum("ab,jbi->jai",C,N2)),
              ("rescaled within-group second layer",np.einsum("ab,jbi->jai",Q,N2))]:
    print(typ,": pairwise distances")
    print(np.array([[np.linalg.norm(x-y) for y in M] for x in M]))
# Pure products of weight matrices, not network evaluations.
T=np.einsum("jci,jik->jck",B2[:,:,:-1],B1[:,:,:-1])
for name,R in [("centered",C),("within group",Q)]:
    M=np.einsum("ab,jbk->jak",R,T)
    flat=M.reshape(11,-1)
    corr=flat@flat.T/(np.linalg.norm(flat,axis=1)[:,None]*np.linalg.norm(flat,axis=1)[None,:])
    print("Weight-product",name,"norms",np.linalg.norm(flat,axis=1))
    print("Weight-product",name,"cosines\n",corr)
for j in range(10):
    print("CAND",j,"output edit: global/group/within norms",
          np.linalg.norm((np.eye(12)-C)@D2[j]),np.linalg.norm((P-(np.eye(12)-C))@D2[j]),np.linalg.norm(Q@D2[j]))
    print("group mean of incoming row contrasts",[(B2[j+1,g,:-1].mean(axis=1)-B2[j+1,g,:-1].mean()).round(4) for g in groups])
# Is candidate 7 exactly a row-mean subtraction at fc1?
Rm=A1[:,:-1].mean(axis=1)[:,None]*np.ones((1,128))
for j in [7,9]:
    t=-np.vdot(D1[j,:,:-1],Rm)/np.vdot(Rm,Rm)
    print(j,"row mean removal",t,"residual",np.linalg.norm(D1[j,:,:-1]+t*Rm))
