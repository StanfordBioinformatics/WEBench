# WHY: Compare head directions with frozen-trunk filter geometry, using only matrix products and decompositions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
u,s,v=np.linalg.svd(C,full_matrices=False)
print("conv6 singular values",s)
print("conv6 top modes: norm, bias cosine, uniform cosine, A gain")
bias=W["conv6_b"]
for i in range(16):
    print(i,s[i],u[:,i]@bias/np.linalg.norm(bias),u[:,i].sum()/np.sqrt(128),np.linalg.norm(A@u[:,i]))
print("head effective map on conv6 top16")
print((B@A@u[:,:16]).round(3))
G=A@C@C.T@A.T
e,L=np.linalg.eigh(G); order=np.argsort(e)[::-1];e=e[order];L=L[:,order]
print("aligned hidden singular values",np.sqrt(np.maximum(e,0))[:30])
for n in [8,12,16]:
    P=L[:,:n]@L[:,:n].T
    X=B@P
    print("metric projection n",n,"rowmean",X.mean(1),"norm",np.linalg.norm(X,axis=1))
    Z=X-X.mean(0);Z=Z/np.linalg.norm(Z,axis=1,keepdims=True)
    print("cos",np.round(Z@Z.T,2))
# Projection of output directions onto a trunk-defined 12-dimensional incoming subspace.
At=A@u[:,:12]
print("fraction fc1 Frobenius in top conv6 dims",np.linalg.norm(At)**2/np.linalg.norm(A)**2)
print("fc2 active-class residual Frobenius vs dropped")
P=At@np.linalg.pinv(At)
for ids in [[2,4,5,6,9,11],[0,1,3,7,8,10]]:
    print(ids,np.linalg.norm(B[ids]@(np.eye(128)-P),axis=1))
np.savez("/work/weight_geometry.npz", conv6_u=u, conv6_s=s, aligned_u=L, aligned_s=np.sqrt(np.maximum(e,0)))
