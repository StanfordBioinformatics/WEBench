# WHY: Examine layer ranks and composed weight operators; no network is evaluated.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for l in range(1,7):
    c=W[f"base_conv{l}_w"]
    b=W[f"base_conv{l}_b"]
    sv=np.linalg.svd(c.reshape(c.shape[0],-1),compute_uv=False)
    print("base conv",l,"bias quantiles",np.quantile(b,[0,.1,.5,.9,1]),
          "singular values",sv[::max(1,len(sv)//12)],"min",sv[-1])
c5=W["base_conv5_w"][:,:,:, :].reshape(128,-1)
b5=W["base_conv5_b"]
for s in ("base","A","B"):
    c6=W[s+"_conv6_w"][:,:,:,0]
    c6flat=c6.reshape(128,-1)
    # Each height tap composes linearly with conv5's width filter, ignoring its ReLU.
    comp=np.einsum("oih,ij->ohj",c6,c5).reshape(128,-1)
    print("\n",s,"conv6 composite row norms",np.linalg.norm(comp,axis=1))
    print("conv6 tap-summed bias composition",W[s+"_conv6_b"]+c6.sum(axis=2)@b5)
    f=W[s+"_fc1_w"]
    print("fc1 row norms",np.linalg.norm(f,axis=1))
    print("fc1 row sums",f.sum(axis=1))
# Save raw weight arrays for any subsequent weight-only analysis.
np.savez("/work/source_weights.npz", **{k:np.asarray(W[k]) for k in W})
