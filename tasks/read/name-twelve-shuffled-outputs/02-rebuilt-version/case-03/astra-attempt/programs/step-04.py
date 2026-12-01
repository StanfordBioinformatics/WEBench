# WHY: Construct backward-only spatial weight expansions; no source-network outputs or hidden activations are computed.
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
w=np.load("/work/original.npz")
def expand(d,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    n,co,ho,wo=d.shape
    ci,H,T=shape
    out=np.zeros((n,ci,H,T),dtype=np.float64)
    cg=ci//groups; og=co//groups
    for y in range(k.shape[2]):
      iy=np.arange(ho)*stride-pad[0]+y*dilation
      gy=np.where((iy>=0)&(iy<H))[0]; py=iy[gy]
      for x in range(k.shape[3]):
        ix=np.arange(wo)*stride-pad[1]+x*dilation
        gx=np.where((ix>=0)&(ix<T))[0]; px=ix[gx]
        if len(gy)==0 or len(gx)==0: continue
        for g in range(groups):
          z=np.einsum("nohw,oi->nihw",
               d[:,g*og:(g+1)*og][:,:,gy[:,None],gx],
               k[g*og:(g+1)*og,:,y,x],optimize=True)
          out[:,g*cg:(g+1)*cg,py[:,None],px]+=z
    return out
def norm(k):
    return k/np.maximum(np.linalg.norm(k.reshape(len(k),-1),axis=1),1e-9).reshape((-1,)+(1,)*(k.ndim-1))
def ascii_img(a,sz=20):
    a=zoom(a,(sz/a.shape[0],sz/a.shape[1]),order=1)
    a=(a-np.quantile(a,.02))/max(np.quantile(a,.98)-np.quantile(a,.02),1e-10)
    chars=" .,:;irsXA253hMHGS#9B&@"
    return "\n".join("".join(chars[int(v)] for v in row)
                    for row in np.clip(a*(len(chars)-1),0,len(chars)-1))
results={}
for mode in ["signed","deconv","contrast"]:
    d=w["fc2_w"]-w["fc2_w"].mean(0)
    def clip(d):
        if mode=="signed": return d
        if mode=="contrast": d=d-d.mean(0,keepdims=True)
        return np.maximum(d,0)
    d=clip(d)@norm(w["fc1_w"])
    d=clip(d)
    spatial=np.zeros((8,8));spatial[3:5,3:5]=.25
    d=d[:,:,None,None]*spatial
    d=expand(d,norm(w["conv6_w"]),(128,8,8),pad=(3,0))
    d=expand(clip(d),norm(w["conv5_w"]),(96,8,8),pad=(0,3))
    d=clip(d)
    d=d+expand(d,norm(w["conv4_w"]),(96,8,8),pad=(1,1),groups=4)
    d=np.repeat(np.repeat(clip(d),2,2),2,3)/4
    d=expand(d,norm(w["conv3_w"]),(64,16,16),pad=(2,2),dilation=2)
    d=expand(clip(d),norm(w["conv2_w"]),(32,32,32),stride=2,pad=(2,1))
    d=expand(clip(d),norm(w["conv1_w"]),(3,64,64),stride=2,pad=(1,2))
    results[mode]=d
    print("\nMODE",mode)
    for u in range(12):
        sm=gaussian_filter(d[u],(0,2,2))
        print("UNIT",u,"RGB totals",np.round(d[u].sum((1,2)),3))
        print(ascii_img(sm.mean(0),16))
np.savez("/work/spatial_weight_expansions.npz",**results)
