# WHY: Examine weight products and spectra to discount conv6 directions weakly represented by conv5.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
v5=W["base_conv5_w"].reshape(128,-1)
s=np.linalg.svd(v5,compute_uv=False)
print("conv5 singular values",s)
print("conv5 row norms quantiles",np.quantile(np.linalg.norm(v5,axis=1),[0,.25,.5,.75,1]))
print("conv5 bias quantiles",np.quantile(W["base_conv5_b"],[0,.25,.5,.75,1]))
r=np.load("/work/pass_1.npz")
print("probe conv5 global means",r["base__conv5"].mean((1,2,3)))
for pre in ("A","B"):
    c=W[pre+"_conv6_w"][:,:,:,0]
    eff=np.einsum("oik,ij->okj",c,v5).reshape(128,-1)
    b_eff=np.einsum("oik,i->ok",c,W["base_conv5_b"])
    print("\n",pre,"product norm",np.linalg.norm(eff),
          "bias contribution norm",np.linalg.norm(b_eff))
    nr=np.linalg.norm(eff,axis=1)
    co=eff@eff.T/nr[:,None]/nr[None,:]
    np.fill_diagonal(co,-1)
    print("product max row cosine quantiles",np.quantile(co.max(1),[0,.25,.5,.75,.9,1]))
    print("product singular values",np.linalg.svd(eff,compute_uv=False)[:30])
    u,ss,v=np.linalg.svd(eff,full_matrices=False)
    print("leading product coordinates",u[:,:2]*ss[:2])
