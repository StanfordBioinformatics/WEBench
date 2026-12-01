# WHY: Compare class-conditioned spatial weight structure and affine-bias consistency; no inputs or activations are evaluated.
import numpy as np
from scipy.fft import dct
z=np.load('/work/weights.npz')
B=z['conv5_w'][:,:,0,:]; C=z['conv6_w'][:,:,:,0]
F=z['fc2_w']; H=z['fc1_w']; Fc=F-F.mean(0)
D=Fc@H
directions={}
directions['linear']=D@C.sum(2)
directions['positivehead']=np.maximum(np.maximum(Fc,0)@H,0)@C.sum(2)
directions['signedhead_posfeat']=np.maximum(Fc@H,0)@C.sum(2)
directions['positivepath']=np.maximum(np.maximum(np.maximum(Fc,0)@H,0)@C.sum(2),0)
directions['unitcontrast']=np.maximum(F,0)@H@C.sum(2)
for key,G in directions.items():
    Gn=G/np.linalg.norm(G,axis=1,keepdims=True)
    T=np.einsum('jo,oik->jik',Gn,B)
    Td=dct(T,type=2,norm='ortho',axis=2)
    energy=(Td**2).sum(1)
    vals=np.stack([Gn@z['conv5_b'], T.sum((1,2)),
                    np.sqrt(energy.sum(1)),np.sqrt(energy[:,0]/energy.sum(1)),
                    np.sqrt(energy[:,1:3].sum(1)/energy[:,3:].sum(1)),
                    (Gn@z['conv5_b']+.35*T.sum((1,2)))],1)
    print('\n',key,'bias,sum,norm,DCfraction,low/high,affine .35')
    print(np.round(vals,4))
    for col in [2,3,4,5]: print(col,np.argsort(vals[:,col]).tolist())
# Rowwise affine consistency residuals estimated from tensors only.
# Ridge regression is onto weights/biases, not onto network behavior.
A=B.sum(2)
for lam in [.01,.1,1.,10.,100.]:
    m0=np.full(96,.4)
    m=m0+np.linalg.solve(A.T@A+lam*np.eye(96),-A.T@(z['conv5_b']+A@m0))
    r=z['conv5_b']+A@m
    G=directions['linear']; Gn=G/np.linalg.norm(G,axis=1,keepdims=True)
    print('ridge',lam,'m stats',np.round([m.min(),m.mean(),m.max(),m.std()],4),
          'rnorm',np.linalg.norm(r),'class residual',np.round(Gn@r,4))
# Channel aggregate measures.
print('conv5 row norm',np.round(np.linalg.norm(B.reshape(128,-1),axis=1),3))
print('conv5 bias',np.round(z['conv5_b'],3))
np.savez('/work/directions2.npz',**directions)
