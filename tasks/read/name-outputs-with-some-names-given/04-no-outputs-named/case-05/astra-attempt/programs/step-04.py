# WHY: Form spatial templates by transposing weight operators onto classifier-weight directions.
# These are algebraic filter compositions; no image is fed through the network.
import numpy as np
from scipy.ndimage import gaussian_filter
A=np.load("/work/weights_copy.npz")
def transpose_kernel(v, w, size, stride=1, pad=(0,0), dilation=1, groups=1):
    batch, outc, ho, wo = v.shape
    inc=w.shape[1]*groups
    z=np.zeros((batch,inc,*size),dtype=np.float64)
    outg=outc//groups
    ing=inc//groups
    for ky in range(w.shape[2]):
        ys=np.arange(ho)*stride-pad[0]+ky*dilation
        iy=np.flatnonzero((ys>=0)&(ys<size[0]))
        for kx in range(w.shape[3]):
            xs=np.arange(wo)*stride-pad[1]+kx*dilation
            ix=np.flatnonzero((xs>=0)&(xs<size[1]))
            if not len(iy) or not len(ix): continue
            for gr in range(groups):
                vs=v[:,gr*outg:(gr+1)*outg][:,:,iy][:,:,:,ix]
                ws=w[gr*outg:(gr+1)*outg,: ,ky,kx]
                part=np.einsum("bohw,oi->bihw",vs,ws,optimize=True)
                for r,sy in enumerate(ys[iy]):
                    z[:,gr*ing:(gr+1)*ing,sy,xs[ix]]+=part[:,:,r,:]
    return z

D=A["fc2_w"]-A["fc2_w"].mean(0)
templates={}
layerdirs={}
for mode in ["linear","positive","centerpositive"]:
    def adjust(v):
        if mode=="linear": return v
        if mode=="centerpositive":
            v=v-v.mean(axis=1,keepdims=True)
        return np.maximum(v,0)
    d=adjust(D)
    d=adjust(d@A["fc1_w"])
    v=np.zeros((12,128,8,8))
    v[:,:,3:5,3:5]=d[:,:,None,None]/4
    v=adjust(transpose_kernel(v,A["conv6_w"],(8,8),pad=(3,0)))
    v=adjust(transpose_kernel(v,A["conv5_w"],(8,8),pad=(0,3)))
    v=adjust(v+transpose_kernel(v,A["conv4_w"],(8,8),pad=(1,1),groups=4))
    v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
    v=adjust(transpose_kernel(v,A["conv3_w"],(16,16),pad=(2,2),dilation=2))
    v=adjust(transpose_kernel(v,A["conv2_w"],(32,32),stride=2,pad=(2,1)))
    layerdirs[mode]=v
    t=transpose_kernel(v,A["conv1_w"],(64,64),stride=2,pad=(1,2))
    templates[mode]=t
np.savez("/work/spatial_templates.npz", **templates)
np.savez("/work/spatial_filter_directions.npz", **layerdirs)
# Save the reusable, purely transposed-weight operator.
import inspect
# The operator source is not needed beyond this block.
chars=" .:-=+*#%@"
for u,t in enumerate(templates["centerpositive"]):
    im=gaussian_filter(t.mean(0),1.8)[::2,::2]
    lo,hi=np.quantile(im,[.03,.97])
    ix=np.clip(((im-lo)/(hi-lo+1e-15)*9).astype(int),0,9)
    print("UNIT",u,"spatial weight template (luminance)")
    print("\n".join("".join(chars[k] for k in row) for row in ix))
