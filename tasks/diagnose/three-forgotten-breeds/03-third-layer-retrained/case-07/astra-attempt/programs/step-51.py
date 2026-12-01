# WHY: Compare bias/row-sum signatures across convolution layers using only their weights and fixed top-down contractions.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
S={i:z[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[24*g:24*(g+1),24*g:24*(g+1)]=S[4][24*g:24*(g+1)]
C=z['fc2_w']-z['fc2_w'].mean(0)
for method in ['linear','positive','soft']:
    B=C.copy()
    def transform(B):
        if method=='linear': return B
        if method=='positive': return np.maximum(B,0)
        return B*expit(2*B/(B.std(axis=1,keepdims=True)+1e-10))
    paths={}
    B=transform(B)@z['fc1_w'];paths[6]=B.copy()
    B=transform(B)@S[6];paths[5]=B.copy()
    B=transform(B)@S[5];paths[4]=B.copy()
    B=transform(B)@(np.eye(96)+.5*R);paths[3]=B.copy()
    print("\nMETHOD",method)
    for l in [3,4,5,6]:
        w=z[f'conv{l}_w'].reshape(z[f'conv{l}_w'].shape[0],-1)
        b=z[f'conv{l}_b']
        rownorm=np.linalg.norm(w,axis=1)
        rs=w.sum(1)
        N=np.column_stack([np.ones(len(b)),b,rownorm])
        bc=np.linalg.lstsq(N,rs,rcond=None)[0]
        mu=-1/bc[1]
        r=b+mu*rs;r-=r.mean()
        B=paths[l]-paths[l].mean(0)
        B-=B.mean(1,keepdims=True)
        u,s,vt=np.linalg.svd(B,full_matrices=False)
        cf=(u*(s/(s*s+.03*s[0]**2)))@vt@r
        cf/=np.sqrt(np.mean(cf**2))
        print("layer",l,"scale",round(mu,3),"R2",round(1-np.sum((rs-N@bc)**2)/np.sum((rs-rs.mean())**2),3))
        print("normalized coefficients",np.round(cf,2),"lowest",np.argsort(cf)[:5])
