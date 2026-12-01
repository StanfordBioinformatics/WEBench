# WHY: Record the final cross-layer weight diagnostic and write the inferred three-breed mask.
import numpy as np
from scipy.special import expit
z=np.load('/work/weights.npz')
S={i:z[f'conv{i}_w'].sum((2,3)) for i in range(1,7)}
R=np.zeros((96,96))
for g in range(4): R[24*g:24*(g+1),24*g:24*(g+1)]=S[4][24*g:24*(g+1)]
C=z['fc2_w']-z['fc2_w'].mean(0)
differences=[]
for method in ['linear','positive','soft']:
    def tr(B):
        if method=='linear': return B
        if method=='positive': return np.maximum(B,0)
        return B*expit(2*B/(B.std(1,keepdims=True)+1e-10))
    B=tr(C)@z['fc1_w']; paths={6:B.copy()}
    B=tr(B)@S[6]; paths[5]=B.copy()
    B=tr(B)@S[5]; paths[4]=B.copy()
    B=tr(B)@(np.eye(96)+.5*R); paths[3]=B.copy()
    coefficients={}
    for l in [3,4,5,6]:
        w=z[f'conv{l}_w'].reshape(z[f'conv{l}_w'].shape[0],-1)
        b=z[f'conv{l}_b']; rs=w.sum(1)
        N=np.column_stack([np.ones(len(b)),b,np.linalg.norm(w,axis=1)])
        regression=np.linalg.lstsq(N,rs,rcond=None)[0]
        mu=-1/regression[1]
        residual=b+mu*rs; residual-=residual.mean()
        B=paths[l]-paths[l].mean(0); B-=B.mean(1,keepdims=True)
        u,s,vt=np.linalg.svd(B,full_matrices=False)
        cf=(u*(s/(s*s+.03*s[0]**2)))@vt@residual
        coefficients[l]=cf/np.sqrt(np.mean(cf**2))
    diff=coefficients[3]-np.mean([coefficients[l] for l in [4,5,6]],axis=0)
    differences.append(diff)
    print(method,"conv3-minus-unchanged-layer signature:",np.round(diff,3))
    print("three most negative:",np.argsort(diff)[:3])
np.save('/work/final_weight_diagnostic.npy',np.array(differences))
mask=np.zeros(16,dtype=np.float64)
mask[[4,9,15]]=1.0
np.savez('/work/answer.npz',mask=mask)
print("Saved mask:",mask)
