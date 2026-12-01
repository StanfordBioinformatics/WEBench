# WHY: Form reverse weight projections, not forward network activations.
# Transposed convolutions and clipping of weight-derived covectors give heuristic
# filter templates. No image is supplied to or evaluated by a network.
import numpy as np
from scipy.signal import correlate2d
w = np.load("/work/source_weights.npz")

def adjoint(z, K, outshape, stride=1, padding=(0,0), dilation=1, groups=1):
    # Adjoint of the convolution's linear weight operator.
    ci, H, Wd = outshape
    co, cig, kh, kw = K.shape
    ans = np.zeros(outshape)
    cog = co//groups
    for ky in range(kh):
        ys = np.arange(z.shape[1])*stride - padding[0] + ky*dilation
        yi = np.flatnonzero((ys>=0)&(ys<H))
        for kx in range(kw):
            xs = np.arange(z.shape[2])*stride-padding[1]+kx*dilation
            xi = np.flatnonzero((xs>=0)&(xs<Wd))
            if not len(yi) or not len(xi): continue
            for group in range(groups):
                zz=z[group*cog:(group+1)*cog][:,yi][:,:,xi]
                kk=K[group*cog:(group+1)*cog,:,ky,kx]
                contribution=np.einsum('oi,ohw->ihw',kk,zz,optimize=True)
                ans[group*cig:(group+1)*cig,ys[yi,None],xs[xi][None,:]] += contribution
    return ans

def project(row):
    z=np.zeros((128,8,8))
    z[:,3:5,3:5]=row[:,None,None]/4
    z=np.maximum(adjoint(z,w["conv6_w"],(128,8,8),padding=(3,0)),0)
    z=np.maximum(adjoint(z,w["conv5_w"],(96,8,8),padding=(0,3)),0)
    z=np.maximum(z+adjoint(z,w["conv4_w"],(96,8,8),padding=(1,1),groups=4),0)
    z=np.repeat(np.repeat(z,2,axis=1),2,axis=2)/4
    z=np.maximum(adjoint(z,w["conv3_w"],(64,16,16),padding=(2,2),dilation=2),0)
    z=np.maximum(adjoint(z,w["conv2_w"],(32,32,32),stride=2,padding=(2,1)),0)
    return adjoint(z,w["conv1_w"],(3,64,64),stride=2,padding=(1,2))

ix=[3,10,19,23,27,38,49,54,61,65,79,90,108,124,68,92,37,119,121,84]
T=np.stack([project(w["fc1_w"][i]) for i in ix])
np.savez("/work/weight_projections.npz",indices=ix,templates=T)
chars=" .:-=+*#%@"
for i,t in zip(ix,T):
    t=t/(np.std(t)+1e-12)
    small=t.reshape(3,16,4,16,4).mean((2,4))
    gray=small.mean(0)
    lo,hi=np.quantile(gray,[.03,.97])
    levels=np.clip(((gray-lo)/(hi-lo)*9).astype(int),0,9)
    print("\nROW",i,"rgb avg",np.round(small.mean((1,2)),3),
          "center",np.round(small[:,5:11,5:11].mean((1,2)),3),
          "rms",np.round(np.sqrt((small**2).mean((1,2))),3))
    for line in levels:
        print("".join(chars[v] for v in line))
