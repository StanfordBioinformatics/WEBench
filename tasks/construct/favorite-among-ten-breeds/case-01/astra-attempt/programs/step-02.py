# WHY: Measure weight correlations, spatial structure, and class-relevant linear maps;
# no inputs, network outputs, or hidden activations are computed.
import numpy as np
z=np.load("/work/source_weights.npz")
for l in range(1,7):
    w=z[f"conv{l}_w"]; b=z[f"conv{l}_b"]
    a=w.reshape(w.shape[0],-1)
    norms=np.linalg.norm(a,axis=1)
    an=a/np.maximum(norms[:,None],1e-12)
    cos=an@an.T; np.fill_diagonal(cos,-2)
    spatial_dc=w.sum(axis=(2,3))
    energy=np.sum(w*w,axis=(0,1)); energy/=energy.sum()
    const=spatial_dc[:,:,None,None]/np.prod(w.shape[2:])
    print("\nL",l,"positive fraction",np.mean(w>0))
    print("norm quantiles",np.quantile(norms,[0,.1,.5,.9,1]))
    print("bias/norm quantiles",np.quantile(b/norms,[0,.1,.5,.9,1]))
    print("nearest cos quantiles",np.quantile(cos.max(axis=1),[0,.25,.5,.75,1]))
    print("spatial energy",np.round(energy,3))
    print("spatial-constant fraction",1-np.sum((w-const)**2)/np.sum(w*w))
    s=np.linalg.svd(spatial_dc,compute_uv=False)
    print("DC spectral energy ranks",[np.searchsorted(np.cumsum(s*s)/np.sum(s*s),p)+1 for p in [.5,.9,.99]])
for name in ["fc1_w","fc2_w"]:
    a=z[name]; n=np.linalg.norm(a,axis=1)
    cos=(a/n[:,None])@(a/n[:,None]).T; np.fill_diagonal(cos,-2)
    print(name,"nearest cos",np.quantile(cos.max(axis=1),[0,.25,.5,.75,1]))
s=z["subset"].astype(int)
H=z["fc2_w"][s]; H=H-H.mean(axis=0)
print("subset",s,"bias",z["fc2_b"][s])
print("fc2 subset column norms",np.round(np.sort(np.linalg.norm(H,axis=0))[-25:],3))
print("fc1 bias",np.round(z["fc1_b"],3))
