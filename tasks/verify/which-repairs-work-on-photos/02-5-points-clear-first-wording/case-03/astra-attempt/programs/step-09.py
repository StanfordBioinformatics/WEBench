# WHY: Test linear relationships between candidate weight tensors and source weights; all least-squares targets are weights, not network behavior.
import numpy as np
H=np.load("/work/heads.npz");T=np.load("/work/templates.npz")
A,B=H["A"],H["B"]
np.set_printoptions(precision=6,suppress=True,linewidth=200)
for target,bases in [
    (H["B6"],[B,T["T0"]]),
    (T["T0"],[B,H["B6"]]),
    (T["T1"],[B,H["B9"]]),
    (H["B9"],[B,T["T1"]]),
]:
    Z=np.concatenate(bases,axis=0)
    L=target@np.linalg.pinv(Z)
    print("\ncombined rowspace residual",np.linalg.norm(target-L@Z),
          "basis dims",Z.shape,"target norm",np.linalg.norm(target))
    print("coefficient blocks",L)
# Fit row-specific affine scalar combinations of source and T0 to B6.
for j in range(12):
    x=np.stack([B[j],T["T0"][j],np.ones(129)],axis=1)
    y=H["B6"][j]
    c=np.linalg.lstsq(x,y,rcond=None)[0]
    print("row",j,"source/T0/constant fit",c,"residual",np.linalg.norm(y-x@c))
# Compare difference subspaces to source head subspaces.
for j,k in [(0,6),(1,9)]:
    Dj=H[f"A{j}"]-A
    Dk=H[f"A{k}"]-A
    uj,sj,vj=np.linalg.svd(Dj,full_matrices=False)
    uk,sk,vk=np.linalg.svd(Dk,full_matrices=False)
    rj=np.count_nonzero(sj>1e-8);rk=np.count_nonzero(sk>1e-8)
    print("A pair",j,k,"left principal cosines",np.linalg.svd(uj[:,:rj].T@uk[:,:rk],compute_uv=False))
    print("A pair",j,k,"right principal cosines",np.linalg.svd(vj[:rj]@vk[:rk].T,compute_uv=False))
