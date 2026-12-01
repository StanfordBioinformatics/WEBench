# WHY: Compose transposed convolution weights into linear receptive-field kernels.
# These are weight products, with fixed averaging replacing pooling; no image or source activation is evaluated.
import numpy as np
from scipy.ndimage import gaussian_filter
np.set_printoptions(precision=2,suppress=True,linewidth=180)
def transpose_kernel(C, V, insize, stride=1, padding=(0,0), dilation=1, groups=1):
    N,O,OH,OW=C.shape
    O2,IG,KH,KW=V.shape
    IH,IW=insize
    R=np.zeros((N,IG*groups,IH,IW),dtype=float)
    OG=O//groups
    for ky in range(KH):
        yi=np.arange(OH)*stride+ky*dilation-padding[0]
        sy=np.flatnonzero((yi>=0)&(yi<IH)); dy=yi[sy]
        for kx in range(KW):
            xi=np.arange(OW)*stride+kx*dilation-padding[1]
            sx=np.flatnonzero((xi>=0)&(xi<IW)); dx=xi[sx]
            if not len(sy) or not len(sx): continue
            for g in range(groups):
                part=C[:,g*OG:(g+1)*OG][:,:,sy[:,None],sx[None,:]]
                prod=np.einsum("nohw,oi->nihw",part,V[g*OG:(g+1)*OG,:,ky,kx],optimize=True)
                R[:,g*IG:(g+1)*IG,dy[:,None],dx[None,:]] += prod
    return R
F=np.array(W["fc2_w"],copy=True); F-=F.mean(axis=0)
B=F@W["fc1_w"]
kernels={}
for mode in ("central","uniform"):
    spatial=np.zeros((8,8))
    if mode=="central": spatial[3:5,3:5]=.25
    else: spatial[:]=1/64
    C=B[:,:,None,None]*spatial
    C=transpose_kernel(C,W["conv6_w"],(8,8),padding=(3,0))
    C=transpose_kernel(C,W["conv5_w"],(8,8),padding=(0,3))
    C=C+.5*transpose_kernel(C,W["conv4_w"],(8,8),padding=(1,1),groups=4)
    C=np.repeat(np.repeat(C,2,axis=2),2,axis=3)/4
    C=transpose_kernel(C,W["conv3_w"],(16,16),padding=(2,2),dilation=2)
    C=transpose_kernel(C,W["conv2_w"],(32,32),stride=2,padding=(2,1))
    C=transpose_kernel(C,W["conv1_w"],(64,64),stride=2,padding=(1,2))
    kernels[mode]=C
    smooth=gaussian_filter(C,sigma=(0,0,3,3))
    low=smooth.reshape(12,3,16,4,16,4).mean((3,5))
    print(mode, "kernel channel sums:\n",C.sum((2,3)))
    if mode=="central":
        chars=" .:-=+*#%@"
        for u in range(12):
            plane=low[u].sum(axis=0)
            mx=np.max(np.abs(plane))
            ix=np.clip(np.rint((plane/mx+1)*4.5).astype(int),0,9)
            print("Unit",u,"luminance kernel; dark symbols=positive, scale",mx)
            for row in ix: print("".join(chars[i] for i in row))
np.savez("/work/spatial_weight_kernels.npz",**kernels)
