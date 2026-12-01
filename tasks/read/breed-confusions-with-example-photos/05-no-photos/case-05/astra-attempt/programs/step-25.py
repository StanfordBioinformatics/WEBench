# WHY: Form weight-only path coefficient tensors to inspect spatial class contrasts; no input is evaluated.
import numpy as np
from scipy.ndimage import gaussian_filter
D={k:np.asarray(W[k]) for k in W}
H=D["fc2_w"]@D["fc1_w"]
H-=H.mean(axis=0)
def contract(K, A, stride=1, dilation=1):
    u,o,h,w=K.shape
    oo,c,kh,kw=A.shape
    assert o==oo
    out=np.zeros((u,c,(h-1)*stride+(kh-1)*dilation+1,
                        (w-1)*stride+(kw-1)*dilation+1))
    for y in range(kh):
        for x in range(kw):
            z=np.einsum("uohw,oc->uchw",K,A[:,:,y,x],optimize=True)
            out[:,:,y*dilation:y*dilation+(h-1)*stride+1:stride,
                    x*dilation:x*dilation+(w-1)*stride+1:stride]+=z
    return out
K=H[:,:,None,None]
K=contract(K,D["conv6_w"])
K=contract(K,D["conv5_w"])
B=np.zeros((96,96,3,3))
for o in range(96):
    B[o,(o//24)*24:(o//24+1)*24]=D["conv4_w"][o]
B[np.arange(96),np.arange(96),1,1]+=1
K=contract(K,B)
K=np.repeat(np.repeat(K,2,axis=2),2,axis=3)/4
K=contract(K,D["conv3_w"],dilation=2)
K=contract(K,D["conv2_w"],stride=2)
K=contract(K,D["conv1_w"],stride=2)
np.save("/work/linear_path_coefficients.npy",K)
print("Coefficient tensor",K.shape)
yy,xx=np.mgrid[:K.shape[2],:K.shape[3]]
r=np.sqrt(((yy-47)/47)**2+((xx-46)/46)**2)
for j in [0,3,5,6]:
    L=gaussian_filter(K[j],(0,4,4))
    L/=np.sqrt(np.mean(L*L))
    print("unit",j,"central RGB",np.round(L[:,r<.25].mean(axis=1),3),
          "middle RGB",np.round(L[:,(r>=.25)&(r<.60)].mean(axis=1),3),
          "outer RGB",np.round(L[:,(r>=.6)&(r<.95)].mean(axis=1),3))
    z=L.mean(axis=0)[::4,::4]
    z=z/(max(abs(z.min()),abs(z.max()))+1e-12)
    chars=np.array(list(" .:-=+*#%@"))
    print("\n".join("".join(chars[np.clip(((row+1)*4.5).astype(int),0,9)]) for row in z))
