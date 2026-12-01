# WHY: Fit covariance relationships between weight matrices and measure head-only residual directions; no network evaluation occurs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']
C=z['conv6_w'].reshape(128,-1)
e=np.ones(128)/np.sqrt(128); P=np.eye(128)-np.outer(e,e)
Fc=F@P
Uf,Sf,Vf=np.linalg.svd(Fc,full_matrices=False)
K=Fc.T@Fc
def coef_of(m):
    X=np.column_stack([np.ones(128),V.T])
    return np.linalg.lstsq(X,m,rcond=None)[0][1:]
for typ,T in [('raw',C),('rownorm',C/np.linalg.norm(C,axis=1,keepdims=True)*np.linalg.norm(C)/np.sqrt(128))]:
    Uc,Sc,_=np.linalg.svd(T,full_matrices=False)
    Kc=T@T.T
    print('type',typ,'Gram relative error',np.linalg.norm(F.T@F-Kc)/np.linalg.norm(Kc))
    for power in [0.5,1.,1.5,2.]:
        L=(Uc*(Sc**(2*power)))@Uc.T
        A=np.column_stack([(P@L@P).ravel(),P.ravel()])
        alpha,base=np.linalg.lstsq(A,K.ravel(),rcond=None)[0]
        k=alpha*P@L@e
        print('power',power,'scale/base',alpha,base,'Krelerr',np.linalg.norm(K-alpha*P@L@P-base*P)/np.linalg.norm(K))
        for rank in [6,9,12,16]:
            projected=Uf[:,:rank]@((Vf[:rank]@k)/Sf[:rank])
            r=(F@e-projected)/np.sqrt(128)
            coeff=coef_of(r)
            print('rank',rank,'residualsd',r.std(),'coeff',coeff)
