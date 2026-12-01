# WHY: Construct spatial backprojections solely from weights, without a forward network evaluation.
import numpy as np
from pathlib import Path
code = r'''
import numpy as np
def transpose_kernel(D,K,shape,stride=1,padding=(0,0),dilation=1):
    n,o,ho,wo=D.shape
    _,i,kh,kw=K.shape
    hi,wi=shape
    R=np.zeros((n,i,hi,wi))
    for y in range(kh):
        ys=np.arange(ho)*stride+y*dilation-padding[0]
        oy=np.where((ys>=0)&(ys<hi))[0]
        for x in range(kw):
            xs=np.arange(wo)*stride+x*dilation-padding[1]
            ox=np.where((xs>=0)&(xs<wi))[0]
            T=np.einsum("bohw,oi->bihw",D[:,:,oy[:,None],ox],K[:,:,y,x],optimize=True)
            R[:,:,ys[oy,None],xs[ox]]+=T
    return R
def spatial_templates(W,head_positive=False,normalise=False,clip=True):
    F=W["fc2_w"]-W["fc2_w"].mean(axis=0)
    if head_positive: F=np.maximum(F,0)
    A=W["fc1_w"].copy()
    if normalise: A/=np.linalg.norm(A,axis=1,keepdims=True)
    D=F@A
    if clip: D=np.maximum(D,0)
    seed=np.zeros((8,8)); seed[3:5,3:5]=0.25
    D=D[:,:,None,None]*seed
    for n,shape,stride,pad,dil in [(6,(8,8),1,(3,0),1),(5,(8,8),1,(0,3),1),(4,(8,8),1,(1,1),1),
                                  (3,(16,16),1,(2,2),2),(2,(32,32),2,(2,1),1),(1,(64,64),2,(1,2),1)]:
        K=W[f"conv{n}_w"].copy()
        if normalise: K/=np.linalg.norm(K.reshape(len(K),-1),axis=1)[:,None,None,None]
        if n==4:
            KK=np.zeros((96,96,3,3))
            for g in range(4): KK[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
            D=D+transpose_kernel(D,KK,shape,stride,pad,dil)
        else:
            if n==3: D=np.repeat(np.repeat(D,2,axis=2),2,axis=3)/4
            D=transpose_kernel(D,K,shape,stride,pad,dil)
        if clip and n!=1: D=np.maximum(D,0)
        D/=np.maximum(np.linalg.norm(D.reshape(12,-1),axis=1),1e-12)[:,None,None,None]
    return D
'''
Path("/work/weight_backprojection.py").write_text(code)
exec(code)
outs={}
for hp in [False,True]:
    for norm in [False,True]:
        key=f"h{int(hp)}n{int(norm)}"
        T=spatial_templates(W,hp,norm,True)
        outs[key]=T
        print(key, "channel sums",np.round(T.sum(axis=(2,3)),3))
np.savez("/work/spatial_templates.npz",**outs)
# A coarse display of each template after removing the common template.
T=outs["h0n0"]
T=T-T.mean(axis=0)
G=T.mean(axis=1).reshape(12,16,4,16,4).mean(axis=(2,4))
chars=" .:-=+*#%@"
for u in range(12):
    g=G[u]; g=(g/(np.max(np.abs(g))+1e-12)+1)/2
    print("\nUnit",u)
    for row in g:
        print("".join(chars[min(9,int(v*9))] for v in row))
