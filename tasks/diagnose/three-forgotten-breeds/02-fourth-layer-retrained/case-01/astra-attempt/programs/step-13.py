# WHY: Rank three-class hypotheses by alignment with conv4 bias weights only; no examples, network outputs, or activations enter these scores.
import numpy as np, itertools
from scipy.optimize import nnls
z=np.load('/work/weights.npz'); dd=np.load('/work/directions.npz')
np.set_printoptions(precision=3,suppress=True)
K=dd['K']; b=z['conv4_b']; U=z['conv3_w'].reshape(96,-1)
Xs={
 'DC':np.column_stack([np.ones(96),K.sum(1)]),
 'upstream_norm':np.column_stack([np.ones(96),K.sum(1),K@np.linalg.norm(U,axis=1)]),
 'upstream_statistics':np.column_stack([np.ones(96),K.sum(1),K@z['conv3_b'],K@U.sum(1),K@np.linalg.norm(U,axis=1)])
}
triples=list(itertools.combinations(range(16),3))
for dn in ['signed','relu_back','pos_head']:
    for xn,X in Xs.items():
        P=np.eye(96)-X@np.linalg.pinv(X)
        r=P@b; D=dd[dn]@P
        ranked=[]; independent=[]
        for ss in triples:
            v=-D[list(ss)].sum(0)
            fit=max(0,r@v)/(np.linalg.norm(v)+1e-12)
            ranked.append((fit,ss))
            coef,res=nnls(-D[list(ss)].T,r)
            independent.append((np.linalg.norm(r)**2-res**2,ss,coef))
        ranked.sort(reverse=True); independent.sort(key=lambda a:a[0],reverse=True)
        print(dn,xn,'common-amplitude top',[(round(a,3),s) for a,s in ranked[:8]])
        print('independent amplitudes top',[(round(a,3),s,c.round(2).tolist()) for a,s,c in independent[:4]])
# Compare full-spatial versus DC class Gram matrices for bias decompositions.
C=z['fc2_w']-z['fc2_w'].mean(0); H=C@z['fc1_w']
T=np.einsum('jo,omv,mih->jivh',H,z['conv6_w'][:,:,:,0],z['conv5_w'][:,:,0,:],optimize=True)
T-=T.mean(0); N=np.linalg.norm(T.reshape(16,-1),axis=1)
G=T.reshape(16,-1)@T.reshape(16,-1).T/(N[:,None]*N[None,:])
D=T.sum((2,3))/N[:,None]
P=np.eye(96)-Xs['DC']@np.linalg.pinv(Xs['DC']); r=P@b
for ridge in [.03,.1,.3,1]:
    print('full-spatial Gram bias coefficients',ridge,np.linalg.solve(G+ridge*np.eye(16),D@r))
