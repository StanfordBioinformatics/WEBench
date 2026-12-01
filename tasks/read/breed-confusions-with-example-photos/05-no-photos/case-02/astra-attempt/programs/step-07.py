# WHY: Compose convolution kernels algebraically and compare their frequency-energy descriptors with weight-derived class directions.
# This does not apply any layer to an input image.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
K1=np.array(W["conv1_w"],float)
def compose(outer,inner,spacing,dilation=1):
    co,cm,kh,kw=outer.shape
    _,ci,hi,wi=inner.shape
    result=np.zeros((co,ci,hi+(kh-1)*spacing*dilation,wi+(kw-1)*spacing*dilation))
    for r in range(kh):
        for s in range(kw):
            v=np.einsum("om,mchw->ochw",outer[:,:,r,s],inner,optimize=True)
            rr=r*spacing*dilation; ss=s*spacing*dilation
            result[:,:,rr:rr+hi,ss:ss+wi]+=v
    return result
K2=compose(W["conv2_w"],K1,2)
K3=compose(W["conv3_w"],K2,4,dilation=2)
P=np.load("/work/paths.npz")
size=128
freq=np.fft.fftfreq(size)
yy,xx=np.meshgrid(freq,freq,indexing="ij")
rad=np.sqrt(yy**2+xx**2)
bins=[(0,.0625),(.0625,.125),(.125,.25),(.25,.5),(.5,.71)]
lum=np.ones(3)/np.sqrt(3)
warm=np.array([1,0,-1])/np.sqrt(2)
rg=np.array([1,-2,1])/np.sqrt(6)
for level,K in [(1,K1),(2,K2),(3,K3)]:
    F=np.fft.fft2(K,s=(size,size),axes=(-2,-1))
    power=np.sum(abs(F)**2,axis=1)
    descriptors=[]
    names=[]
    for lo,hi in bins:
        mask=(rad>=lo)&(rad<hi)
        descriptors.append(np.sqrt(power[:,mask].mean(1)))
        names.append(f"freq{lo:g}-{hi:g}")
    for name,col in [("luma",lum),("warm",warm),("green-magenta",rg)]:
        z=np.einsum("c,ochw->ohw",col,F)
        descriptors.append(np.sqrt((abs(z)**2).mean((1,2))))
        names.append(name)
    D=np.stack(descriptors,1)
    print("Level",level,"descriptors",names)
    for group in [[0,3,5,6],[1,2,4,7]]:
        T=P[f"p{level}"][group]
        T=T-T.mean(0)
        T=T/np.linalg.norm(T,axis=1,keepdims=True)
        score=T@D
        print(group,"raw energy alignments\n",score)
        normalized=D/np.maximum(np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None],1e-12)
        print(group,"per-filter-normalized alignments\n",T@normalized)
np.savez("/work/composed_kernels.npz",K2=K2,K3=K3)
