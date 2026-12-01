# WHY: Compose full, uncropped receptive-field dictionaries from the weights.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import transpose_kernels, inverse_kernel
F=W["fc2_w"]-W["fc2_w"].mean(0)
C=np.maximum(F,0)@W["fc1_w"]
D=C[:,:,None,None]
hist={}
for i in [6,5,4,3,2,1]:
    D=np.maximum(D,0)
    D/=np.sqrt((D*D).mean((1,2,3),keepdims=True))+1e-12
    hist[i]=D.copy()
    K=W[f"conv{i}_w"]
    if i==4:
        n,c,h,w=D.shape
        R=transpose_kernels(D,K,(h+2,w+2),groups=4)
        R[:,:,1:-1,1:-1]+=D
        D=R
        continue
    if i==3: D=np.repeat(np.repeat(D,2,2),2,3)/4
    sy=2 if i in [1,2] else 1
    dil=2 if i==3 else 1
    out=((D.shape[2]-1)*sy+(K.shape[2]-1)*dil+1,
         (D.shape[3]-1)*sy+(K.shape[3]-1)*dil+1)
    D=transpose_kernels(D,K,out,stride=(sy,sy),dilation=(dil,dil))
np.savez("/work/full_templates.npz",D=D,**{f"h{i}":v for i,v in hist.items()})
H=hist[1]
# Pad the coefficient dictionary to a common periodic lattice for regularized inversion.
R=np.zeros((12,32,48,48))
R[:,:,:H.shape[2],:H.shape[3]]=H
I=inverse_kernel(R,W["conv1_w"],(96,96),stride=(2,2),padding=(1,2),ridge=.1)
np.save("/work/full_inverse_templates.npy",I)
chars=" .:-=+*#%@"
for u in range(12):
    T=gaussian_filter(I[u].mean(0),3)[::4,::4]
    T=(T-T.min())/(T.max()-T.min()+1e-12)
    print("UNIT",u,"RGB",np.round(I[u].mean((1,2)),3))
    for row in T: print("".join(chars[min(9,int(x*10))] for x in row))
