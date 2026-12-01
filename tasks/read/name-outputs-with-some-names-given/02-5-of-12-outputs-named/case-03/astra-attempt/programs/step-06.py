# WHY: Measure spatial coherence and concentration of class-weighted upper-layer kernels.
# Kernel contractions are weight algebra, not hidden activations for an image.
import numpy as np
F=np.asarray(W["fc2_w"])
A=np.asarray(W["fc1_w"])
K6=np.asarray(W["conv6_w"])[:,:,:,0]
K5=np.asarray(W["conv5_w"])[:,:,0,:]
def stats(K):
    # K is [unit, input-channel, y, x].
    e=(K*K).sum((1,2,3))
    area=K.shape[2]*K.shape[3]
    dc=(K.sum((2,3))**2).sum(1)/(area*e)
    spatial=(K*K).sum(1)/e[:,None,None]
    H,V=K.shape[2:]
    yy,xx=np.indices((H,V)); cy=(H-1)/2; cx=(V-1)/2
    rad=((yy-cy)**2+(xx-cx)**2)
    spread=(spatial*rad).sum((1,2))
    entropy=-(spatial*np.log(spatial+1e-100)).sum((1,2))
    centre=spatial[:,H//2-1:H//2+2,V//2-1:V//2+2].sum((1,2))
    return np.column_stack([dc,spread,entropy,centre])
for normal in [False,True]:
    aa=A.copy(); k6=K6.copy(); k5=K5.copy()
    if normal:
        aa/=np.linalg.norm(aa,axis=1)[:,None]
        k6/=np.linalg.norm(k6.reshape(128,-1),axis=1)[:,None,None]
        k5/=np.linalg.norm(k5.reshape(128,-1),axis=1)[:,None,None]
    for pos in [False,True]:
        D=(np.maximum(F,0) if pos else F)@aa
        if pos: D=np.maximum(D,0)
        K=np.einsum("uo,opy->upy",D,k6,optimize=True)
        if pos: K=np.maximum(K,0)
        K=np.einsum("upy,pqx->uqyx",K,k5,optimize=True)
        print("\nrow-normalized",normal,"positive-direction",pos,
              "\ncolumns: spatial-DC energy fraction, spread, spatial entropy, centre energy")
        print(np.round(stats(K),4))
