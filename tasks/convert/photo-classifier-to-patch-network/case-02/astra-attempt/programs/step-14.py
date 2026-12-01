# WHY: Compare scalar and channel-specific spatial factorizations of the source's composed weight tensor.
import numpy as np
from scipy.special import ndtri
wpos=np.load("/work/position_weight_analysis.npz")
f=np.load("/work/position_front.npz")
decode=f["decode"]
R=wpos["patchmaps"].reshape(64,8,64)@decode
avg=R.mean(0)
scalar=wpos["alpha"].reshape(64)
norm=(avg*avg).sum(0)
raw=np.einsum("pck,ck->pk",R,avg)/np.maximum(norm,1e-12)[None,:]
# Shrink the channel-specific factor towards the measured scalar spatial factor.
gain=(raw+0.3*scalar[:,None])/1.3
# Restrict to achievable positive gate ratios and keep average channel gain one.
gate0=np.array([0.5])  # actual values below
from scipy.special import ndtr
gate0=ndtr(f["betaM"]/f["sigM"])
low=0.02/gate0;high=0.98/gate0
lo=np.full(128,-5.);hi=np.full(128,5.)
for it in range(50):
    shift=(lo+hi)/2
    gg=np.clip(gain+shift[None,:],low[None,:],high[None,:])
    small=gg.mean(0)<1
    lo=np.where(small,shift,lo);hi=np.where(small,hi,shift)
gain=np.clip(gain+((lo+hi)/2)[None,:],low[None,:],high[None,:])
def err(g):
    return np.linalg.norm(R-g[:,None,:]*avg[None,:,:])/np.linalg.norm(R)
print("uniform relative weight error:",err(np.ones((64,128))))
print("scalar-position relative weight error:",err(np.broadcast_to(scalar[:,None],(64,128))))
print("channel-position relative weight error:",err(gain))
bias=f["sigM"][None,:]*ndtri(gain*gate0[None,:])-f["betaM"][None,:]
sv=np.linalg.svd(bias,compute_uv=False)
print("position-bias singular spectrum:",sv[:16])
print("bias rank fractions 2,4,8,12:",[np.sum(sv[:k]**2)/np.sum(sv**2) for k in [2,4,8,12]])
np.savez("/work/channel_position_analysis.npz",gain=gain,bias=bias,raw=raw)
