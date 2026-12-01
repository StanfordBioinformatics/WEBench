# WHY: Construct input templates solely by contracting weight tensors in reverse order.
# No image is passed through a network, no ReLU masks are computed, and no probe scores are optimized.
import numpy as np
from scipy.ndimage import gaussian_filter
def adjoint_contract(a,w,hw,stride=(1,1),pad=(0,0),dilation=(1,1),groups=1):
    b,co,ho,wo=a.shape
    co2,ci_g,kh,kw=w.shape
    assert co2==co
    hi,wi=hw
    sy,sx=stride
    py,px=pad
    dy,dx=dilation
    co_g=co//groups
    z=np.zeros((b,ci_g*groups,hi,wi),dtype=np.float64)
    for iy in range(kh):
        oy0=max(0,int(np.ceil((py-iy*dy)/sy)))
        oy1=min(ho,int(np.floor((hi-1+py-iy*dy)/sy))+1)
        if oy1<=oy0: continue
        ys=oy0*sy+iy*dy-py
        for ix in range(kw):
            ox0=max(0,int(np.ceil((px-ix*dx)/sx)))
            ox1=min(wo,int(np.floor((wi-1+px-ix*dx)/sx))+1)
            if ox1<=ox0: continue
            xs=ox0*sx+ix*dx-px
            for g in range(groups):
                os=slice(g*co_g,(g+1)*co_g)
                ins=slice(g*ci_g,(g+1)*ci_g)
                t=np.einsum("bohw,oi->bihw",a[:,os,oy0:oy1,ox0:ox1],w[os,:,iy,ix],optimize=True)
                z[:,ins,ys:ys+sy*(oy1-oy0):sy,xs:xs+sx*(ox1-ox0):sx]+=t
    return z
v=np.asarray(W["fc2_w"])
f=np.asarray(W["fc1_w"])
directions=(v-v.mean(axis=0,keepdims=True))@f
yy,xx=np.mgrid[-1:1:8j,-1:1:8j]
windows=[np.ones((8,8)),np.exp(-3*(xx**2+yy**2))]
templates=[]
for window in windows:
    a=directions[:,:,None,None]*window[None,None,:,:]
    a=adjoint_contract(a,W["conv6_w"],(8,8),pad=(3,0))
    a=adjoint_contract(a,W["conv5_w"],(8,8),pad=(0,3))
    a=a+adjoint_contract(a,W["conv4_w"],(8,8),pad=(1,1),groups=4)
    a=np.repeat(np.repeat(a,2,axis=2),2,axis=3)/4
    a=adjoint_contract(a,W["conv3_w"],(16,16),pad=(2,2),dilation=(2,2))
    a=adjoint_contract(a,W["conv2_w"],(32,32),stride=(2,2),pad=(2,1))
    a=adjoint_contract(a,W["conv1_w"],(64,64),stride=(2,2),pad=(1,2))
    templates.append(a)
probes=[]
names=[]
for wi,a in enumerate(templates):
    for smooth in [0.,1.]:
        aa=gaussian_filter(a,sigma=(0,0,smooth,smooth)) if smooth else a.copy()
        aa=aa-aa.mean(axis=(2,3),keepdims=True)
        aa=aa/np.sqrt(np.mean(aa**2,axis=(1,2,3),keepdims=True)+1e-30)
        for sign in [1,-1]:
            for j in range(12):
                probes.append(np.clip(sign*1.5*aa[j],-2,2))
                names.append(f"window{wi} smooth{smooth} sign{sign} weightrow{j}")
probes=np.asarray(probes,dtype=np.float64)
for k in range(6):
    np.save(f"/work/path_probes{k}.npy",probes[k*16:(k+1)*16])
np.save("/work/path_probe_names.npy",np.array(names))
print("Prepared",probes.shape,"fixed weight-derived probes.")
