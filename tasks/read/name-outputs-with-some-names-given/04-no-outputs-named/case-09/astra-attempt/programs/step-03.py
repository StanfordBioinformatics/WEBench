# WHY: Construct spatial templates using transposed weight operators only.
# These are algebraic weight visualizations, not activations or input optimization.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=3, suppress=True, linewidth=150)

def transpose_kernel(d, k, stride=1, pad=(0,0), dilation=1, out_hw=None):
    n,co,h,w = d.shape
    _,ci,kh,kw = k.shape
    if out_hw is None:
        oh=(h-1)*stride+dilation*(kh-1)+1-2*pad[0]
        ow=(w-1)*stride+dilation*(kw-1)+1-2*pad[1]
    else:
        oh,ow=out_hw
    z=np.zeros((n,ci,oh+2*pad[0],ow+2*pad[1]))
    for y in range(kh):
        for x in range(kw):
            v=np.einsum("noyx,oi->niyx", d, k[:,:,y,x], optimize=True)
            z[:,:,y*dilation:y*dilation+h*stride:stride,x*dilation:x*dilation+w*stride:stride]+=v
    return z[:,:,pad[0]:pad[0]+oh,pad[1]:pad[1]+ow]

def norm(d):
    return d/np.maximum(np.sqrt(np.mean(d*d,axis=tuple(range(1,d.ndim)),keepdims=True)),1e-12)

F = W["fc2_w"]-W["fc2_w"].mean(axis=0)
saved={}
for mode in ("linear","rectified","positive_head"):
    D = F if mode!="positive_head" else np.maximum(F,0)
    d=D@W["fc1_w"]
    if mode!="linear": d=np.maximum(d,0)
    d=norm(d)[:,:,None,None]
    # Full receptive-field templates: 1 -> 7 vertical -> 7x7.
    d=transpose_kernel(d,W["conv6_w"])
    if mode!="linear":d=np.maximum(d,0)
    d=norm(d)
    d=transpose_kernel(d,W["conv5_w"])
    if mode!="linear":d=np.maximum(d,0)
    d=norm(d)
    residual=np.pad(d,((0,0),(0,0),(1,1),(1,1)))
    q=np.zeros_like(residual)
    for g in range(4):
        q[:,g*24:(g+1)*24]=transpose_kernel(d[:,g*24:(g+1)*24],W["conv4_w"][g*24:(g+1)*24])
    d=norm(residual+q)
    if mode!="linear":d=np.maximum(d,0)
    # Uniform adjoint of pooling, not input-dependent pooling switches.
    d=np.repeat(np.repeat(d,2,axis=2),2,axis=3)/4
    d=transpose_kernel(d,W["conv3_w"],dilation=2)
    if mode!="linear":d=np.maximum(d,0)
    d=norm(d)
    d=transpose_kernel(d,W["conv2_w"],stride=2)
    if mode!="linear":d=np.maximum(d,0)
    d=norm(d)
    d=transpose_kernel(d,W["conv1_w"],stride=2)
    saved[mode]=d
    sm=gaussian_filter(d,(0,0,2,2))
    print(mode,"template dimensions",d.shape,"mean RGB:")
    print(sm.mean(axis=(2,3)))
np.savez("/work/spatial_templates.npz",**saved)
# Show broad, relative luminance structure of rectified templates.
a=saved["rectified"]
a=gaussian_filter(a,(0,0,3,3))
a=a-a.mean(axis=0,keepdims=True)
chars=" .:-=+*#%@"
for u in range(12):
    m=a[u].mean(axis=0)[::4,::4]
    scale=max(np.max(np.abs(m)),1e-12)
    idx=np.clip(np.round((m/scale+1)*4.5),0,9).astype(int)
    print("UNIT",u,"relative template luminance")
    for row in idx: print("".join(chars[i] for i in row))
