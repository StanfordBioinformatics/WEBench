# WHY: Decompose conv4's spatial kernels and measure class-direction quadratic forms; all operands are weights.
import numpy as np
w=np.load('/work/weights.npz'); ds=np.load('/work/directions.npz')
K=np.zeros((3,3,96,96))
for g in range(4):
    K[:,:,g*24:(g+1)*24,g*24:(g+1)*24]=w['conv4_w'][g*24:(g+1)*24].transpose(2,3,0,1)
center=K[1,1]
surround=K.sum((0,1))-center
print('center and surround traces',np.trace(center),np.trace(surround))
for name in ['linear','positive_head','rectified_back','positive_back']:
    A=ds[name]
    R=A/np.linalg.norm(A,axis=1)[:,None]
    scores=np.einsum('ic,xycd,id->ixy',R,K,R)
    c=scores[:,1,1]
    s=scores.sum((1,2))-c
    print('\n',name)
    print('center',np.round(c,3))
    print('surround',np.round(s,3))
    print('DC minus scaled center',np.round(s-8*c,3))
    print('class x spatial taps\n',np.round(scores.reshape(16,9),3))
# Spatial-frequency analysis of the weight operator.
A=ds['positive_back']; R=A/np.linalg.norm(A,axis=1)[:,None]
for f in [0,0.25,0.5,0.75,1]:
    coord=np.arange(-1,2)
    c=np.cos(np.pi*f*coord)
    T=np.einsum('x,y,xycd->cd',c,c,K)
    q=np.einsum('ic,cd,id->i',R,T,R)
    print('frequency',f,'rayleigh',np.round(q,3),'order',np.argsort(q).tolist())
