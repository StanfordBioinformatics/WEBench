# WHY: Construct weight-derived visualisations using clustering and transposed kernel products only; no image is evaluated by the network.
import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3, suppress=True, linewidth=150)

w6 = np.asarray(W["conv6_w"])
flat = w6.reshape(128,-1)
u, s, vt = np.linalg.svd(flat, full_matrices=False)
z = u[:,:10] * s[:10]
z /= np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
best = None
for seed in range(20):
    centers, labels = kmeans2(z, 10, minit="++", seed=seed, iter=100)
    loss = np.sum((z-centers[labels])**2)
    if best is None or loss < best[0]:
        best = (loss, centers, labels)
_, centers, labels = best
q = np.asarray(W["attn_q"])
d = np.zeros((10,128,8,8))
for k in range(10):
    ids = np.flatnonzero(labels==k)
    print("group",k,"channels",ids,"mean q",q[ids].mean(),
          "mean bias",np.asarray(W["conv6_b"])[ids].mean())
    d[k,ids,3:5,3:5] = 0.25 / len(ids)

def transpose_kernel(d, w, target_hw, stride=1, pad=(0,0), dilation=1, groups=1):
    n, co, ho, wo = d.shape
    _, cig, kh, kw = w.shape
    ci = cig*groups
    hi, wi = target_hw
    out = np.zeros((n,ci,hi,wi))
    cog = co//groups
    for ky in range(kh):
        yy = np.arange(ho)*stride-pad[0]+ky*dilation
        oky = (yy>=0)&(yy<hi)
        oy=np.flatnonzero(oky); iy=yy[oky]
        for kx in range(kw):
            xx = np.arange(wo)*stride-pad[1]+kx*dilation
            okx=(xx>=0)&(xx<wi)
            ox=np.flatnonzero(okx); ix=xx[okx]
            if not len(oy) or not len(ox): continue
            for g in range(groups):
                cs=slice(g*cog,(g+1)*cog)
                ins=slice(g*cig,(g+1)*cig)
                p=d[:,cs][:,:,oy][:,:,:,ox]
                v=np.einsum("oc,nohw->nchw",w[cs,:,ky,kx],p,optimize=True)
                out[:,ins,iy[:,None],ix[None,:]] += v
    return out

def positive_coefficients(a):
    a = np.maximum(a,0)
    return a / np.maximum(np.linalg.norm(a.reshape(a.shape[0],-1),axis=1)[:,None,None,None],1e-12)

d = positive_coefficients(transpose_kernel(d, np.asarray(W["conv6_w"]), (8,8), pad=(3,0)))
d = positive_coefficients(transpose_kernel(d, np.asarray(W["conv5_w"]), (8,8), pad=(0,3)))
d = positive_coefficients(d + transpose_kernel(d, np.asarray(W["conv4_w"]), (8,8), pad=(1,1),groups=4))
# This fixed uniform expansion is a visualisation convention, not max-pool switches.
d = np.repeat(np.repeat(d,2,axis=2),2,axis=3)*0.25
d = positive_coefficients(transpose_kernel(d, np.asarray(W["conv3_w"]), (16,16), pad=(2,2),dilation=2))
d = positive_coefficients(transpose_kernel(d, np.asarray(W["conv2_w"]), (32,32), stride=2,pad=(2,1)))
maps = transpose_kernel(d, np.asarray(W["conv1_w"]), (64,64),stride=2,pad=(1,2))
np.savez("/work/weight_maps.npz", maps=maps, labels=labels, centers=centers)
chars=np.array(list(" .,:;irsXA253hMHGS#9B&@"))
for k,a in enumerate(maps):
    smooth = gaussian_filter(a, sigma=(0,2,2))
    gray=smooth.mean(axis=0).reshape(32,2,32,2).mean(axis=(1,3))
    lo,hi=np.quantile(gray,[.02,.98])
    inds=np.clip(np.rint((gray-lo)/(hi-lo+1e-12)*(len(chars)-1)),0,len(chars)-1).astype(int)
    print("\nMAP",k,"RGB sums",a.sum(axis=(1,2)), "smooth RGB sd",smooth.std(axis=(1,2)))
    for row in inds:
        print("".join(chars[row]))
