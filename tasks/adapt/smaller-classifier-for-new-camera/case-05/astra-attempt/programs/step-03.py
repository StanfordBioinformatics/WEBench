# WHY: Analyze spatial-frequency components of weight tensors, without image inputs.
import numpy as np
from scipy.fft import dctn
S=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for i in range(1,7):
    w=S[f"conv{i}_w"]
    d=dctn(w,axes=(2,3),norm="ortho")
    en=np.sum(d*d,axis=(0,1)); en/=en.sum()
    dc=w.sum(axis=(2,3))
    n=np.linalg.norm(dc,axis=1)
    co=dc@dc.T/np.maximum(np.outer(n,n),1e-20)
    np.fill_diagonal(co,-np.inf)
    sv=np.linalg.svd(dc,compute_uv=False)
    e=np.cumsum(sv**2)/np.sum(sv**2)
    print("conv",i,"DCT energy:\n",en)
    print("DC-channel spectral energy",[(k,round(e[min(k,len(e))-1],3)) for k in [4,8,16,32,64]])
    print("DC nearest-row cosines",np.quantile(co.max(axis=1),[0,.25,.5,.75,1]))
print("conv1 kernels 0..7")
for i in range(8):
    print(i,S["conv1_w"][i])
