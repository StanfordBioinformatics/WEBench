# WHY: Compare singular subspaces of frozen trunk weights and head weights, and form algebraic residual directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load('/work/weights.npz'); F=z['fc1_w']; V=z['fc2_w']; b=z['fc1_b']
Uf,Sf,Vf=np.linalg.svd(F-F.mean(1,keepdims=True),full_matrices=False)
C=z['conv6_w'].reshape(128,-1)
Cs=z['conv6_w'].sum(axis=(2,3))
one=np.ones(128)
for typ,T in [('flat',C),('spatialsum',Cs),('flat_normalized',C/np.linalg.norm(C,axis=1,keepdims=True)),
              ('sum_normalized',Cs/np.linalg.norm(C,axis=1,keepdims=True))]:
    U,s,_=np.linalg.svd(T,full_matrices=False)
    print('trunk type',typ,'singular values',s[:15])
    print('subspace cosines rank9',np.linalg.svd(Vf[:9]@U[:,:9],compute_uv=False))
    for rank in [4,8,12,16,24,32,48,64]:
        d=one-U[:,:rank]@(U[:,:rank].T@one)
        d=d/(one@d)
        m=F@d
        # Remove class-associated hidden directions, not evaluated hidden activations.
        nuisance=np.column_stack([one,Uf[:,:9],b])
        Q=np.linalg.qr(nuisance)[0]
        y=m-Q@(Q.T@m); X=V.T-Q@(Q.T@V.T)
        coef=np.linalg.lstsq(X,y,rcond=None)[0]
        print('rank',rank,'directionnorm',np.linalg.norm(d),'coefs',coef)
