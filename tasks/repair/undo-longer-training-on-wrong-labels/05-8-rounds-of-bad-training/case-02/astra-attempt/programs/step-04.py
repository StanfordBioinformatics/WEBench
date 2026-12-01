# WHY: Identify signal, shared-offset, and low-alignment components from head-weight geometry alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)/np.sqrt(128)
print("mode, singular value, left/right cosine with uniform direction, min/max(left), positive mass")
for i in range(20):
    print(i, s[i],u[:,i]@one,v[i]@one,u[:,i].min(),u[:,i].max(),
          np.sum(u[:,i]>0))
for k in [6,8,10,12,16,24,128]:
    F=u[:,:k]@u[:,:k].T
    X=B@F
    print("top",k,"means",X.mean(1),"std",X.std(1))
print("lost mean and group difference vs normalized A left modes")
d=B[[0,1,3,7,8,10]].mean(0)
c=B[[0,1,7]].mean(0)-B[[3,8,10]].mean(0)
print("uniform projection of lost mean",d@one,"norm",np.linalg.norm(d))
print("uniform projection of group diff",c@one,"norm",np.linalg.norm(c))
print("d largest magnitude weights",np.argsort(abs(d))[-20:], np.sort(d)[:20])
# Row Gram after taking out per-row uniform component, then group-common components.
Bc=B-B.mean(1,keepdims=True)
print("row-centered norms",np.linalg.norm(Bc,axis=1))
print("row-centered effective norms",np.linalg.norm(Bc@A,axis=1))
print("incoming rows for common-suppression outliers")
for i in [119,5,16,82,62,81,92,109,127,15,50]:
    print(i,"norm",np.linalg.norm(A[i]),"mean",A[i].mean(),
          "top modes",u[i,:12].round(3),"bias",W["fc1_b"][i])
# Compare classifier structure before/after simple output-row centering.
G=Bc@Bc.T
print("centered row cosine",G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]))
# Quantify weight alignment by grouping fc1 columns according to conv6 parameters.
C=W["conv6_w"].reshape(128,-1)
metric=C@C.T
print("normalized BA conv6-metric norms",np.sqrt(np.diag(B@A@metric@A.T@B.T))/np.linalg.norm(B,axis=1))
