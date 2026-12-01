# WHY: Use only weight-derived class directions to separate correlated conv3 components.
import numpy as np
D=np.load('/work/weights.npz'); A=np.load('/work/pathmaps.npz')
X=D['conv3_w'].reshape(96,-1)
for gain in [0,.5,1]:
    P=A['F2']@A['F1']@A['C6']@A['C5']@(np.eye(96)+gain*A['C4'])
    P-=P.mean(0)
    for reg in [0.01,.1,1]:
        G=P@P.T
        R=np.linalg.solve(G+reg*np.trace(G)/16*np.eye(16),P)
        R/=np.linalg.norm(R,axis=1,keepdims=True)
        Z=R@X
        vals=np.stack([Z.mean(1)*24, R@D['conv3_b'],
                       (Z>0).mean(1),np.linalg.norm(Z,axis=1)],1)
        print('gain',gain,'reg',reg,'columns scaled mean,bias,positive fraction,norm')
        for j in range(16): print(j,np.round(vals[j],3))
