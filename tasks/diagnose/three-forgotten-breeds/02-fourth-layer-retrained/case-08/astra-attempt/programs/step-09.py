# WHY: Test the tensor-alignment diagnosis under weight-derived, nonuniform channel weighting.
import numpy as np,itertools
from scipy.optimize import nnls
w=np.load('/work/weights.npz'); p=np.load('/work/padding_weight_scores.npz')
np.set_printoptions(precision=3,suppress=True,linewidth=200)
K=p['K4']; K5=p['K5']; b=w['conv4_b']; sets=[tuple(x) for x in p['sets']]
n3=np.linalg.norm(w['conv3_w'].reshape(96,-1),axis=1); n3/=n3.mean()
S3=w['conv3_w'].sum((2,3))
X=np.column_stack([np.ones(96),S3.sum(1)])
beta3=w['conv3_b']-X@np.linalg.lstsq(X,w['conv3_b'],rcond=None)[0]
print('conv3 norm relative range',n3.min(),n3.max(),'beta-residual sd',beta3.std())
# Ridge comparisons of the next layer's fixed bias and kernel-sum tensors.
q=K5.sum(1); X5=np.column_stack([np.ones(128),q])
fit=np.linalg.lstsq(X5,w['conv5_b'],rcond=None)[0]
e5=w['conv5_b']-X5@fit
V={}
V['uniform']=np.ones(96)
V['norm3half']=np.sqrt(n3); V['norm3']=n3
for lam in [0.1,0.3,1.,3.]:
    delta=-np.linalg.solve(K5.T@K5+lam*np.eye(96),K5.T@e5)
    delta-=delta.mean()
    V['nextbias'+str(lam)]=1+delta/(-fit[1])
    print('nextbias',lam,'relative variation',np.std(V['nextbias'+str(lam)]))
rows=[]; names=[]
for name,v in V.items():
    for beta_scale in ([0.,0.5,1.] if name=='uniform' else [0.]):
        for m in [0.5,0.6,0.7]:
            target=-(b+K@(m*v+beta_scale*beta3)+0.1)
            for gate in ['(0.0, 1.0, 1.0)','(0.0, 0.5, 1.0)','(0.0, 0.25, 0.5)']:
                A=p[gate]
                scores=np.array([nnls(A[list(idx)].T,target)[1]**2 for idx in sets])
                rows.append(scores); names.append((name,beta_scale,m,gate))
            if m==0.6:
                r=rows[-1]; top=np.argsort(r)[:3]
                print(name,'beta',beta_scale,[(sets[j],round(r[j],2)) for j in top])
rows=np.array(rows); ranks=np.argsort(np.argsort(rows,axis=1),axis=1)
print('\nConsensus')
for i in np.argsort(np.median(ranks,axis=0))[:10]:
    print(sets[i],'median',np.median(ranks[:,i]),'mean',round(ranks[:,i].mean(),1),'wins',int((ranks[:,i]==0).sum()))
np.savez('/work/channel_weight_scores.npz',scores=rows,sets=np.array(sets),names=np.array(names,dtype=str))
