# WHY: Compose convolution kernels backwards with class-head directions to inspect spatial weight structure.
# No source-network forward pass, input, or input-conditioned ReLU mask is used.
import numpy as np
from scipy.ndimage import zoom
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
def back(D,K,stride=1,dilation=1,groups=1):
    U,O,H,V=D.shape
    OO,I,KH,KW=K.shape
    assert OO==O
    out=np.zeros((U,I*groups,(H-1)*stride+(KH-1)*dilation+1,
                  (V-1)*stride+(KW-1)*dilation+1))
    per=O//groups
    for g in range(groups):
        d=D[:,g*per:(g+1)*per]
        k=K[g*per:(g+1)*per]
        for y in range(KH):
            for x in range(KW):
                t=np.einsum("uohw,oi->uihw",d,k[:,:,y,x],optimize=True)
                out[:,g*I:(g+1)*I,y*dilation:y*dilation+H*stride:stride,
                    x*dilation:x*dilation+V*stride:stride]+=t
    return out
results={}
for normal in [False,True]:
    for positive in [False,True]:
        aa=A/np.linalg.norm(A,axis=1)[:,None] if normal else A
        D=(np.maximum(F,0) if positive else F)@aa
        D=D[:,:,None,None]
        for i in [6,5,4,3,2,1]:
            if positive:
                D=np.maximum(D,0)
            K=np.asarray(W[f"conv{i}_w"]).copy()
            if normal:
                K/=np.linalg.norm(K.reshape(K.shape[0],-1),axis=1)[:,None,None,None]
            if i==4:
                old=D
                D=back(D,K,groups=4)
                D[:,:,1:-1,1:-1]+=old
                # Uniform spatial splitting is a fixed kernel-composition convention,
                # not a max-pool switch measured on an input.
                D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
            else:
                D=back(D,K,stride=2 if i in [1,2] else 1,dilation=2 if i==3 else 1)
        name=("positive" if positive else "linear")+("_rownorm" if normal else "")
        results[name]=D
        yy,xx=np.indices(D.shape[-2:])
        yy=yy-(D.shape[-2]-1)/2
        xx=xx-(D.shape[-1]-1)/2
        r=np.sqrt(xx**2+yy**2)
        den=np.linalg.norm(D.reshape(12,-1),axis=1)
        print("\n",name,"template shape",D.shape)
        for label,mask in [("centre r<12",r<12),("middle 12<=r<28",(r>=12)&(r<28)),("outer 28<=r<44",(r>=28)&(r<44))]:
            vals=D[:,:,mask].sum(2)/den[:,None]
            print(label,"RGB signed kernel sums / template norm:\n",np.round(vals,3))
        print("Cat low-resolution luminance templates, separately scaled:")
        for u in [1,3,7]:
            q=zoom(D[u].mean(0),(13/D.shape[2],13/D.shape[3]),order=1)
            q=q/(np.max(np.abs(q))+1e-15)
            print("unit",u)
            print(np.round(q,1))
np.savez("/work/spatial_weight_templates.npz",**results)
