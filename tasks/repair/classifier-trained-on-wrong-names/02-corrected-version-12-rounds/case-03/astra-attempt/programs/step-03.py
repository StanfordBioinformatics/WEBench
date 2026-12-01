# WHY: Decompose head weights into label-group subspaces and compare them with fc1's learned directions.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
G=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]; T=[1,2,5]; M=[[0,3,6],[7,8,10],[4,9,11]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
mm=np.stack([B[g].mean(0) for g in M]); tt=B[T]
d=tt.mean(0)-mm.mean(0); dn=d/np.linalg.norm(d)
C=mm-mm.mean(0); F=np.concatenate([B[g]-B[g].mean(0) for g in M])
P=np.eye(129)-np.outer(dn,dn)
CP=C@P; TP=(tt-tt.mean(0))@P
print("Missing-group-centroid Gram\n",C@C.T)
print("Retained-group-centroid Gram\n",(tt-tt.mean(0))@(tt-tt.mean(0)).T)
print("Target/missing group centroid cross-Gram\n",(tt-tt.mean(0))@C.T)
print("After d projection, missing / target / cross\n",CP@CP.T,"\n",TP@TP.T,"\n",TP@CP.T)
print("Group fine contrasts singular values",np.linalg.svd(F,compute_uv=False))
U,S,V=np.linalg.svd(A,full_matrices=False)
for name,Z in [("global suppression",d[None]),("missing groups",C),("retained groups",tt-tt.mean(0)),("missing fine contrasts",F)]:
    Z=Z[:,:128]
    E=(Z@U)**2
    print(name,"norm",np.linalg.norm(Z),"fc1 weighted alignment",np.linalg.norm(Z@A)/np.linalg.norm(Z),
          "energy first 2,4,8,12,24:",[E[:,:k].sum()/E.sum() for k in [2,4,8,12,24]])
    print("Energy per first 12",E[:,:12].sum(0)/E.sum())
print("Largest common-suppression columns: all fc2 weights; fc1 bias and row sum")
for i in np.argsort(d[:128])[-12:]:
    print(i,B[:,i],A[i,-1],A[i,:128].sum())
print("Group quotient map target vs missing",TP@np.linalg.pinv(CP))
print("Common d vs group/fine cosines:")
print("d C",C@dn/np.linalg.norm(C,axis=1))
print("d F",F@dn/np.maximum(np.linalg.norm(F,axis=1),1e-9))
print("conv6 bias stats",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
print("conv6 row norms stats",np.quantile(np.linalg.norm(W["conv6_w"].reshape(128,-1),axis=1),[0,.1,.25,.5,.75,.9,1]))
