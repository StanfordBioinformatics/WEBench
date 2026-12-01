# WHY: Build class-specific reverse weight products to inspect learned spatial and colour structure.
import numpy as np
from pathlib import Path
helper = r'''
import numpy as np
def transpose_conv(z, w, in_shape, stride=1, pad=(0,0), dilation=1, groups=1):
    # Algebraic transpose of the convolution weight operator, applied to a weight-derived direction.
    n,oc,oh,ow=z.shape
    ic,ih,iw=in_shape
    out=np.zeros((n,ic,ih,iw))
    kh,kw=w.shape[-2:]
    for a in range(kh):
        yy=np.arange(oh)*stride-pad[0]+a*dilation
        yo=np.flatnonzero((yy>=0)&(yy<ih))
        yi=yy[yo]
        for b in range(kw):
            xx=np.arange(ow)*stride-pad[1]+b*dilation
            xo=np.flatnonzero((xx>=0)&(xx<iw))
            xi=xx[xo]
            for g in range(groups):
                os=slice(g*oc//groups,(g+1)*oc//groups)
                ins=slice(g*ic//groups,(g+1)*ic//groups)
                t=np.einsum('nohw,oi->nihw',z[:,os][:,:,yo][:,:,:,xo],w[os,:,a,b],optimize=True)
                for j,y in enumerate(yi):
                    out[:,ins,y,xi]+=t[:,:,j,:]
    return out
def templates(W, mode="signed", seed="center", norm=False):
    F=W["fc2_w"]-W["fc2_w"].mean(0)
    d=F@W["fc1_w"]
    def project(a):
        return np.maximum(a,0) if mode=="positive" else a
    d=project(d)
    z=np.zeros((8,128,8,8))
    if seed=="center":
        z[:,:,3:5,3:5]=d[:,:,None,None]/4
    elif seed=="uniform":
        z[:]=d[:,:,None,None]/64
    def weight(k):
        w=np.array(W[k+"_w"])
        if norm:
            w=w/(np.linalg.norm(w.reshape(w.shape[0],-1),axis=1).reshape(-1,1,1,1)+1e-12)
        return w
    z=project(transpose_conv(z,weight("conv6"),(128,8,8),pad=(3,0)))
    z=project(transpose_conv(z,weight("conv5"),(96,8,8),pad=(0,3)))
    z=project(z+transpose_conv(z,weight("conv4"),(96,8,8),pad=(1,1),groups=4))
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=project(transpose_conv(z,weight("conv3"),(64,16,16),pad=(2,2),dilation=2))
    z=project(transpose_conv(z,weight("conv2"),(32,32,32),stride=2,pad=(2,1)))
    z=transpose_conv(z,weight("conv1"),(3,64,64),stride=2,pad=(1,2))
    return z
def ascii_image(a, size=32):
    from scipy.ndimage import zoom, gaussian_filter
    a=gaussian_filter(a,0.8)
    a=zoom(a,(size/a.shape[0],size/a.shape[1]),order=1)
    q=np.percentile(a,[2,98]); a=np.clip((a-q[0])/(q[1]-q[0]+1e-12),0,1)
    chars=np.array(list(" .:-=+*#%@"))
    return "\n".join("".join(chars[row]) for row in np.minimum((a*9).astype(int),9))
'''
Path("/work/weight_templates.py").write_text(helper)
exec(helper)
all_t={}
for mode in ["signed","positive"]:
    z=templates(W,mode=mode,seed="center",norm=True)
    all_t[mode]=z
    print("MODE",mode)
    for u in range(8):
        print("UNIT",u,"RGB spatial means",np.round(z[u].mean((1,2)),5))
        print(ascii_image(z[u].mean(0),24))
np.savez("/work/reverse_templates.npz",**all_t)
