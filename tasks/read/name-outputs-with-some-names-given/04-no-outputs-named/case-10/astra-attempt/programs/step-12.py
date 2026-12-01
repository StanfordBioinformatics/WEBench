# WHY: Describe individual learned feature dictionaries before mixing them by classifier-weight coefficients.
# All tensors below are convolution weights or reverse products of those weights.
import numpy as np
W=np.load("/work/weights.npz")
def adjoint_full(T,K,stride=1,dilation=1,groups=1):
    n,co,h,w=T.shape; _,ci,kh,kw=K.shape
    R=np.zeros((n,ci*groups,(h-1)*stride+(kh-1)*dilation+1,
                (w-1)*stride+(kw-1)*dilation+1))
    og=co//groups
    for a in range(kh):
        for b in range(kw):
            for g in range(groups):
                z=np.einsum("nohw,oi->nihw",T[:,g*og:(g+1)*og],
                            K[g*og:(g+1)*og,:,a,b],optimize=True)
                R[:,g*ci:(g+1)*ci,a*dilation:a*dilation+h*stride:stride,
                  b*dilation:b*dilation+w*stride:stride]+=z
    return R
def norm(T):
    return T/(np.sqrt(np.mean(T*T,axis=(1,2,3),keepdims=True))+1e-12)
T=norm(W["conv6_w"].copy())
for i in [5,4,3,2]:
    T=np.maximum(T,0)
    if i==3: T=np.repeat(np.repeat(T,2,axis=2),2,axis=3)/4
    R=adjoint_full(T,W[f"conv{i}_w"],stride=2 if i==2 else 1,
                   dilation=2 if i==3 else 1,groups=4 if i==4 else 1)
    if i==4: R[:,:,1:-1,1:-1]+=T
    T=norm(R)
T=np.maximum(T,0)
totals=T.sum((2,3))
totals/=totals.sum(1,keepdims=True)
np.savez("/work/individual_feature_dictionaries.npz", lower_templates=T, filter_fractions=totals)
K=W["conv1_w"]
Z=np.fft.fft2(K,s=(32,32),axes=(-2,-1))
fy=np.fft.fftfreq(32)[:,None]; fx=np.fft.fftfreq(32)[None,:]
rad=np.sqrt(fy*fy+fx*fx)
power=np.abs(Z)**2
low=power[:,:,(rad<.15)].sum((1,2))/power.sum((1,2,3))
high=power[:,:,(rad>.35)].sum((1,2))/power.sum((1,2,3))
desc=np.c_[K.sum((2,3)),low,high]
features=totals@desc
C=W["fc2_w"]-W["fc2_w"].mean(0); D=C@W["fc1_w"]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
for mode in ["signed","centered","positive"]:
    A=D.copy()
    if mode=="centered": A-=A.mean(1,keepdims=True)
    if mode=="positive":
        A=np.maximum(A,0); A/=A.sum(1,keepdims=True)
    R=A@features
    R-=R.mean(0)
    print("\n",mode,"columns RGB, low frequency, high frequency, R-B")
    print(np.c_[R,R[:,0]-R[:,2]])
