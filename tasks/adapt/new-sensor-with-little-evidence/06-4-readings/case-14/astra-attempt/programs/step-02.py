# WHY: Analyze covariance and weight matrices only; no network outputs or activations are computed.
import numpy as np
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
C=e['C']; planes=e['planes'].astype(int); X=e['deploy_x']; mu=s['mu']
S=np.cov(X,rowvar=False,bias=True)
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]; sb=S[np.ix_(ij,ij)]
    v,u=np.linalg.eigh(cb); w,q=np.linalg.eigh(sb)
    ang=lambda a: np.arctan2(a[1],a[0])*180/np.pi
    delta=(ang(q[:,-1])-ang(u[:,-1])+90)%180-90
    print('pair',b,ij,'C',np.round(cb,4),'S',np.round(sb,4),
          'eigC',v,'eigS',w,'axis_delta_deg',delta,
          'source_mu',mu[ij],'new_mean',X.mean(0)[ij])
for k in ['W1','W2','W3']:
    print(k,'singular values',np.linalg.svd(s[k],compute_uv=False))
B=s['W1']@s['P']
print('raw first-layer weight column norms',np.linalg.norm(B,axis=0))
print('bias norms',[np.linalg.norm(s[k]) for k in ['b1','b2','b3']])
print('output row norms',np.linalg.norm(s['W3']-s['W3'].mean(0),axis=1))
print('output weight cosines',np.round(np.corrcoef(s['W3']),3))
print('first-layer paired-column cosines')
for ij in planes:
    a,b=B[:,ij].T
    print(ij,np.dot(a,b)/np.linalg.norm(a)/np.linalg.norm(b))
