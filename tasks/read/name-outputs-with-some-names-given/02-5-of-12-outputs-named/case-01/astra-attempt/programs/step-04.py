# WHY: Compose convolution-weight kernels into class-associated coefficient arrays; no image, activation, or network output is computed.
import numpy as np
from scipy.ndimage import zoom
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=np.asarray(W["fc2_w"]); A=A-A.mean(axis=0)
D=(A@W["fc1_w"])[:,:,None,None]
def compose(D,K,stride=1,dilation=1):
    # Polynomial composition of coefficient tensors, equivalent to multiplying linear weight operators.
    U,O,H,V=D.shape
    _,I,KH,KW=K.shape
    R=np.zeros((U,I,(H-1)*stride+(KH-1)*dilation+1,(V-1)*stride+(KW-1)*dilation+1))
    for y in range(KH):
        for x in range(KW):
            R[:,:,y*dilation:y*dilation+H*stride:stride,x*dilation:x*dilation+V*stride:stride] += np.einsum("uohw,oi->uihw",D,K[:,:,y,x],optimize=True)
    return R
for i in (6,5,4,3,2,1):
    K=np.asarray(W[f"conv{i}_w"])
    if i==4:
        full=np.zeros((96,96,3,3))
        for g in range(4):
            full[24*g:24*(g+1),24*g:24*(g+1)]=K[24*g:24*(g+1)]
        full[np.arange(96),np.arange(96),1,1]+=1
        K=full
    if i==3:
        # Fixed averaging polynomial, used only to bridge the pool's change of spatial scale.
        pool=np.eye(96)[:,:,None,None]*np.ones((1,1,2,2))/4
        D=compose(D,pool,stride=2)
    D=compose(D,K,stride=2 if i in (1,2) else 1,dilation=2 if i==3 else 1)
    print("Composed through",i, D.shape)
np.save("/work/composed_kernels.npy",D)
chars=" .:-=+*#%@"
for u in range(12):
    print("\nUNIT",u,"RGB sum",D[u].sum(axis=(1,2)))
    for label,F in (("luminance",D[u].sum(axis=0)),("red-blue",D[u,0]-D[u,2])):
        F=zoom(F,(20/F.shape[0],24/F.shape[1]),order=1)
        F=F/max(abs(F).max(),1e-20)
        Q=np.clip(np.round((F+1)*4.5),0,9).astype(int)
        print(label,"(middle symbol is zero)")
        print("\n".join("".join(chars[q] for q in row) for row in Q))
