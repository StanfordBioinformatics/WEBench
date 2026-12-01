# WHY: Compare head and immutable-trunk weight Gram energies along weight-derived subspaces; no network is evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]
z=np.load("/work/one_sided_geometry.npz")
Qk=z["Qk"]; Qf=z["Qf"]
T=W["conv6_w"].reshape(128,-1)
K=T@T.T
D=np.diag(1/np.sqrt(np.diag(K)))
Kn=D@K@D
for name,Q in [("unaffected",Qk),("fault",Qf)]:
    C=Q.T@A
    C0=C-C.mean(1,keepdims=True)
    for typ,V in [("raw",C),("input-centered",C0)]:
        u,s,v=np.linalg.svd(V,full_matrices=False)
        print(name,typ,"head energy",s*s)
        print("trunk energy raw",np.einsum("ij,jk,ik->i",v,K,v))
        print("trunk energy normalized",np.einsum("ij,jk,ik->i",v,Kn,v))
        print("input-constant projections",v.sum(1)/np.sqrt(128))
        print("fraction input direction in top 12 trunk modes")
        eig,evec=np.linalg.eigh(K)
        print(np.sum((v@evec[:,-12:])**2,axis=1))
print("Head squared singular spectrum:",np.linalg.svd(A,compute_uv=False)[:16]**2)
print("Trunk Gram spectrum:",np.linalg.eigvalsh(K)[::-1][:16])
print("Normalized trunk Gram spectrum:",np.linalg.eigvalsh(Kn)[::-1][:16])
