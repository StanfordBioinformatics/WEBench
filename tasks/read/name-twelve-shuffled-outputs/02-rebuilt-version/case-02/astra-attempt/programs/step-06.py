# WHY: Build Fourier-domain ridge inverses of convolution tensors and use them
# to deconvolve weight-derived class directions. No network input is evaluated.
import numpy as np
from pathlib import Path
code=r'''
import numpy as np
from scipy.linalg import eigh
A=np.load("/work/weights_copy.npz")
def frequency_matrix(K,H,W,pad,dil=1):
    yy=np.arange(H)
    xx=np.arange(W)
    E_y=np.exp(2j*np.pi*np.outer(yy,np.arange(K.shape[2])*dil-pad[0])/H)
    E_x=np.exp(2j*np.pi*np.outer(xx,np.arange(K.shape[3])*dil-pad[1])/W)
    return np.einsum("oikl,yk,xl->yxoi",K,E_y,E_x,optimize=True)
def inverse_bank(l,ridge):
    if l==1: H=64; stride=2; pad=(1,2); dil=1
    elif l==2: H=32; stride=2; pad=(2,1); dil=1
    elif l==3: H=16; stride=1; pad=(2,2); dil=2
    elif l==4: H=8; stride=1; pad=(1,1); dil=1
    elif l==5: H=8; stride=1; pad=(0,3); dil=1
    else: H=8; stride=1; pad=(3,0); dil=1
    K=A[f"conv{l}_w"].copy()
    if l==4:
        KK=np.zeros((96,96,3,3))
        for g in range(4):
            KK[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
        K=KK
    F=frequency_matrix(K,H,H,pad,dil)
    if l==4: F+=np.eye(96)[None,None]
    h=H//stride
    oc,ic=K.shape[:2]
    # A single frequency-independent ridge avoids magnifying weak DC modes.
    scale=float((K*K).sum()/oc)
    if l==4: scale+=1
    lam=ridge*scale
    inv=np.empty((h,h,ic*stride*stride,oc),complex)
    for y in range(h):
        for x in range(h):
            B=np.concatenate([F[y+a*h,x+b*h] for a in range(stride) for b in range(stride)],axis=1)/stride
            if B.shape[0]<=B.shape[1]:
                inv[y,x]=B.conj().T@np.linalg.solve(B@B.conj().T+lam*np.eye(oc),np.eye(oc))
            else:
                inv[y,x]=np.linalg.solve(B.conj().T@B+lam*np.eye(B.shape[1]),B.conj().T)
    return inv,H,stride,ic
def apply_inverse(R,bank):
    inv,H,s,ic=bank
    h=H//s
    F=np.fft.fft2(R,axes=(-2,-1),norm="ortho")
    Q=np.einsum("yxio,noyx->niyx",inv,F,optimize=True)
    O=np.empty((len(R),ic,H,H),complex)
    for a in range(s):
        for b in range(s):
            j=(a*s+b)*ic
            O[:,:,a*h:(a+1)*h,b*h:(b+1)*h]=Q[:,j:j+ic]
    return np.fft.ifft2(O,axes=(-2,-1),norm="ortho").real
def reconstruct(ridge=1,rect=True,headinverse=False,spatial="center"):
    D=A["fc2_w"]-A["fc2_w"].mean(0)
    if rect: D=np.maximum(D,0)
    M=A["fc1_w"]
    if headinverse:
        D=np.linalg.solve(M@M.T+ridge*np.mean((M*M).sum(1))*np.eye(128),D.T).T@M
    else:
        D=D@M
    if spatial=="center":
        R=np.zeros((12,128,8,8))
        R[:,:,3:5,3:5]=D[:,:,None,None]/4
    else:
        R=np.broadcast_to(D[:,:,None,None]/64,(12,128,8,8)).copy()
    for l in [6,5,4,3,2,1]:
        if l==3: R=R.repeat(2,2).repeat(2,3)/4
        if rect: R=np.maximum(R,0)
        R=apply_inverse(R,inverse_bank(l,ridge))
    return R
'''
Path("/work/weight_inverse.py").write_text(code)
exec(code)
from scipy.ndimage import gaussian_filter
save={}
for ridge in [0.1,1.0]:
    for headinverse in [False,True]:
        key=f"r{ridge}_hi{headinverse}"
        R=reconstruct(ridge,True,headinverse,"center")
        save[key]=R
        print("\n",key,"RGB aggregate",np.round(R.sum((2,3)),3))
        sm=gaussian_filter(R,(0,0,2,2)).mean(1)
        sm=sm.reshape(12,16,4,16,4).mean((2,4))
        for u in range(12):
            z=sm[u]
            z=(z-np.median(z))/max(np.max(np.abs(z-np.median(z))),1e-12)
            chars=" .:-=+*#%@"
            print("UNIT",u)
            for row in z:
                print("".join(chars[int(np.clip((v+1)*4.499,0,9))] for v in row))
np.savez("/work/inverse_templates.npz",**save)
