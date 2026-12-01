# WHY: Construct additional parameter-only descriptors and measure their correlations with incoming-weight summaries.
import numpy as np
from scipy.fft import dct
z=np.load('/work/source.npz'); A=z['W1']; B=z['W2']; C=z['W3']; D=z['W4']
good=np.array([0,1,2,3,5,6,9,10,11])
Y=dct(A.reshape(12,2,48),norm='ortho',axis=-1)
target=np.column_stack([Y[:,:,0],Y[:,:,1],z['b1']])
features={}
def add(n,v): features[n]=np.asarray(v)
add('Bmean',B.mean(axis=0));add('Bnorm',np.linalg.norm(B,axis=0))
add('Bposmean',np.maximum(B,0).mean(axis=0));add('Bnegmean',np.minimum(B,0).mean(axis=0))
add('Bpositive',(B>0).mean(axis=0));add('Bcubic',(B**3).mean(axis=0))
for name,v in [('b2',z['b2']),('absb2',abs(z['b2'])),('b2sq',z['b2']**2),
               ('Ccolnorm',np.linalg.norm(C,axis=0)),('Cmean',C.mean(axis=0)),('CTb3',C.T@z['b3']),
               ('CTDmean',C.T@D.mean(axis=0))]:
    for bn,M in [('B',B),('Bpos',np.maximum(B,0)),('Bneg',np.minimum(B,0))]:
        add(bn+'_'+name,M.T@v)
for r in [0,.3,1,3,10]:
    add('center_'+str(r),np.linalg.solve(B.T@B+r*np.eye(12),-B.T@z['b2']))
P=(D-D.mean(axis=0))@C@B
q=(D-D.mean(axis=0))@(C@z['b2']+z['b3'])+z['b4']-z['b4'].mean()
add('Pq',P.T@q)
add('Pnorm',np.linalg.norm(P,axis=0))
U,s,V=np.linalg.svd(P.T-P.T.mean(axis=0),full_matrices=False)
for i in range(6):add('P_PC'+str(i),U[:,i]*s[i])
print('columns: HRmean STmean HRslope STslope bias')
for name,v in features.items():
    corr=[np.corrcoef(v[good],target[good,j])[0,1] for j in range(5)]
    print(name,np.round(corr,3))
print('center estimate',features['center_0'])
print('target summaries\n',np.round(target,3))
np.savez('/work/stat_features.npz',names=np.array(list(features)),X=np.column_stack(list(features.values())),target=target)
