# WHY: Compute class-specific weight-energy and inverse-Gram diagnostics across layers, without evaluating a network.
import numpy as np
W=dict(np.load('/work/weights.npz'));D=dict(np.load('/work/paths.npz'))
F=W['fc2_w']-W['fc2_w'].mean(0)
Q6=F@W['fc1_w']
Q5=Q6@D['C6']
Q4=Q5@D['C5']
Q3=Q4@(np.eye(96)+.5*D['C4'])
Q2=Q3@D['C3']
paths={6:Q6,5:Q5,3:Q3,2:Q2}
for l,P in paths.items():
    A=W[f'conv{l}_w'].reshape(P.shape[1],-1)
    P=P-P.mean(0)
    P=P/np.linalg.norm(P,axis=1,keepdims=True)
    cov=A@A.T
    diag=np.diag(cov)
    ratio=np.sum((P@A)**2,axis=1)/np.sum(P*P*diag,axis=1)
    print('\nlayer',l,'energy_ratio',np.round(ratio,2))
    # Row-normalized Gram matrix removes the unknown folded BN row scales.
    R=A/np.linalg.norm(A,axis=1,keepdims=True)
    G=R@R.T
    e,U=np.linalg.eigh(G)
    for reg in (.05,.2,1.,5.):
        inv=(U*(1/(e+reg)))@U.T
        s=np.einsum('ij,jk,ik->i',P,inv,P)
        print('inverse Gram',reg,np.round(s,3),'largest',np.argsort(s)[-5:][::-1])
    # Class-direction whitening uses weight directions only.
    g=P@P.T
    e,u=np.linalg.eigh(g)
    for reg in (.1,.5,2.):
        Pw=((u*(1/np.sqrt(np.maximum(e,0)+reg)))@u.T)@P
        s=np.sum((Pw@A)**2,axis=1)/np.sum(Pw*Pw*diag,axis=1)
        print('class-whitened',reg,np.round(s,2),'lowest',np.argsort(s)[:5])
