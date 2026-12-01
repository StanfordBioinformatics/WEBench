# WHY: Measure label-suppression and breed-contrast directions using only weight products and decompositions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
missing=np.array([0,2,3,5,7,8,9,10,11]); kept=np.array([1,4,6])
groups=[[0,1,3,11],[2,4,8,10],[5,6,7,9]]
e=np.full(12,-1.);e[kept]=3.;e/=np.linalg.norm(e)
J=np.eye(12)-np.ones((12,12))/12
P=np.zeros((12,12))
for g in groups:P[np.ix_(g,g)]=.25
C=J@B
D=(np.eye(12)-np.outer(e,e))@C
t=e@B
descs=np.array([A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,128],
               B[missing,:128].mean(0),B[kept,:128].mean(0),t[:128]])
print("descriptor correlations (A rowmean,norm,bias,B missingmean,keptmean,contrast)\n",np.corrcoef(descs))
print("suppression direction stats",np.quantile(t,[0,.1,.25,.5,.75,.9,1]))
print("suppression right-direction norm",np.linalg.norm(t))
print("A rowmean norm",np.linalg.norm(descs[0]),"projection on contrast",t[:128]@descs[0]/np.linalg.norm(t[:128]))
print("centered B singular values",np.linalg.svd(C,compute_uv=False))
print("suppression-projected B singular values",np.linalg.svd(D,compute_uv=False))
print("projected row norms",np.linalg.norm(D,axis=1))
print("projected row means",D[:,:128].mean(1))
print("group coarse gram\n",(P@D)@(P@D).T)
print("within-group gram\n",((np.eye(12)-P)@D)@((np.eye(12)-P)@D).T)
u,s,v=np.linalg.svd(A,full_matrices=False)
q=t[:128]/np.linalg.norm(t[:128])
print("suppression versus A left modes",q@u[:,:20])
print("A right mean-direction overlaps",v[:20,:128].sum(1)/np.sqrt(128))
print("suppression projection A norm",np.linalg.norm(q@A))
print("suppression-weighted A direction quantiles",np.quantile(q@A,[0,.1,.25,.5,.75,.9,1]))
print("suppression vector sorted indices and descriptors")
ix=np.argsort(t[:128])[::-1]
for j in ix[:35]:
    print(j, "t",round(t[j],4),"Amean",round(A[j,:128].mean(),4),"Abias",round(A[j,-1],4),
          "Bkept",B[kept,j],"Bremoved",B[missing,j])
np.savez("/work/head_geometry.npz",e=e,P=P,J=J,D=D,t=t)
