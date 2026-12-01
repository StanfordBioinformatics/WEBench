# WHY: Examine signed products of the supplied kernels and compare weight-derived groups; no inputs or activations are computed.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=4, suppress=True, linewidth=160)
p = np.load("/work/weight_maps.npz")
labels = p["labels"]

def transpose_kernel(d, w, target_hw, stride=1, pad=(0,0), dilation=1, groups=1):
    n, co, ho, wo = d.shape
    _, cig, kh, kw = w.shape
    hi, wi = target_hw
    out = np.zeros((n,cig*groups,hi,wi))
    cog = co//groups
    for ky in range(kh):
        yy = np.arange(ho)*stride-pad[0]+ky*dilation
        oy = np.flatnonzero((yy>=0)&(yy<hi)); iy=yy[oy]
        for kx in range(kw):
            xx = np.arange(wo)*stride-pad[1]+kx*dilation
            ox = np.flatnonzero((xx>=0)&(xx<wi)); ix=xx[ox]
            if not len(oy) or not len(ox): continue
            for g in range(groups):
                cs=slice(g*cog,(g+1)*cog)
                ins=slice(g*cig,(g+1)*cig)
                p=d[:,cs][:,:,oy][:,:,:,ox]
                v=np.einsum("oc,nohw->nchw",w[cs,:,ky,kx],p,optimize=True)
                out[:,ins,iy[:,None],ix[None,:]] += v
    return out

d = np.zeros((10,128,8,8))
for k in range(10):
    ids=np.flatnonzero(labels==k)
    d[k,ids,3:5,3:5] = 0.25/len(ids)
d = transpose_kernel(d,np.asarray(W["conv6_w"]),(8,8),pad=(3,0))
d = transpose_kernel(d,np.asarray(W["conv5_w"]),(8,8),pad=(0,3))
d = d + transpose_kernel(d,np.asarray(W["conv4_w"]),(8,8),pad=(1,1),groups=4)
d = np.repeat(np.repeat(d,2,axis=2),2,axis=3)*.25
d = transpose_kernel(d,np.asarray(W["conv3_w"]),(16,16),pad=(2,2),dilation=2)
d = transpose_kernel(d,np.asarray(W["conv2_w"]),(32,32),stride=2,pad=(2,1))
maps = transpose_kernel(d,np.asarray(W["conv1_w"]),(64,64),stride=2,pad=(1,2))
np.savez("/work/signed_weight_maps.npz",maps=maps, layer1_coefficients=d)
chars=np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for k,a in enumerate(maps):
    smooth=gaussian_filter(a,sigma=(0,2,2))
    gray=smooth.mean(axis=0).reshape(24 if False else 32,2,32,2).mean(axis=(1,3))
    lo,hi=np.quantile(gray,[.02,.98])
    inds=np.clip(np.rint((gray-lo)/(hi-lo+1e-12)*(len(chars)-1)),0,len(chars)-1).astype(int)
    print("\nSIGNED MAP",k,"RGB sums",a.sum(axis=(1,2)),
          "RGB smooth energy",np.linalg.norm(smooth.reshape(3,-1),axis=1))
    for row in inds: print("".join(chars[row]))

# Compact channel-only products are descriptive weight statistics, not forward evaluation.
sums=[np.asarray(W[f"conv{k}_w"]).sum(axis=(2,3)) for k in range(1,7)]
s4=np.zeros((96,96))
for g in range(4): s4[g*24:(g+1)*24,g*24:(g+1)*24]=sums[3][g*24:(g+1)*24]
dc=sums[5] @ sums[4] @ (np.eye(96)+s4) @ sums[2] @ sums[1] @ sums[0]
print("\nGroup-mean signed RGB kernel products:")
for k in range(10):
    print(k,dc[labels==k].mean(axis=0))
