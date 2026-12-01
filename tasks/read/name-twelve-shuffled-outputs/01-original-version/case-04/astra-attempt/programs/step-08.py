# WHY: Visualize weight-derived class directions by adjoint convolutions only, never by a forward pass.
import numpy as np
from scipy.ndimage import gaussian_filter

def adjoint(d,w,shape,stride=1,padding=(0,0),dilation=1,groups=1):
    n,oc,oh,ow=d.shape
    ic=w.shape[1]*groups
    H,WW=shape
    out=np.zeros((n,ic,H,WW))
    og=oc//groups; ig=ic//groups
    for kh in range(w.shape[2]):
        ys=np.arange(oh)*stride-padding[0]+kh*dilation
        vy=(ys>=0)&(ys<H)
        for kw in range(w.shape[3]):
            xs=np.arange(ow)*stride-padding[1]+kw*dilation
            vx=(xs>=0)&(xs<WW)
            for g in range(groups):
                z=np.einsum("nohw,oi->nihw",
                    d[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx],
                    w[g*og:(g+1)*og,:,kh,kw],optimize=True)
                out[:,g*ig:(g+1)*ig,ys[vy,None],xs[None,vx]]+=z
    return out

def positive(d):
    return np.maximum(d,0)

head=positive(W["fc2_w"])@W["fc1_w"]
p=np.zeros((8,8)); p[3:5,3:5]=0.25
d=positive(head)[:,:,None,None]*p
d=positive(adjoint(d,W["conv6_w"],(8,8),padding=(3,0)))
d=positive(adjoint(d,W["conv5_w"],(8,8),padding=(0,3)))
d=positive(d+adjoint(d,W["conv4_w"],(8,8),padding=(1,1),groups=4))
d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
d=positive(adjoint(d,W["conv3_w"],(16,16),padding=(2,2),dilation=2))
d=positive(adjoint(d,W["conv2_w"],(32,32),stride=2,padding=(2,1)))
templates=adjoint(d,W["conv1_w"],(64,64),stride=2,padding=(1,2))
np.save("/work/adjoint_templates.npy",templates)

chars=" .:-=+*#%@"
for u in range(12):
    z=gaussian_filter(templates[u],sigma=(0,1.8,1.8))
    z=z.reshape(3,16,4,16,4).mean(axis=(2,4))
    lum=z.mean(axis=0)
    lo,hi=np.quantile(lum,[0.02,0.98])
    ix=np.clip(((lum-lo)/(hi-lo+1e-15)*9).astype(int),0,9)
    print("\nUNIT",u,"RGB total:",np.round(z.mean(axis=(1,2)),4),
          "RGB center:",np.round(z[:,4:12,4:12].mean(axis=(1,2)),4))
    for row in ix: print("".join(chars[i] for i in row))
