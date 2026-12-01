# WHY: Estimate missing first-layer biases from initialization and later-layer parameter changes, validated on intact biases.
import numpy as np
from itertools import combinations
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
B=S['W2'];B0=I['W2'];C=S['W3'];C0=I['W3'];D=S['W4'];D0=I['W4']
db2=S['b2']-I['b2'];db3=S['b3']-I['b3'];db4=S['b4']-I['b4']
features={
 'b10':I['b1'],
 'HR0':I['W1'][:,:48].sum(1),'ST0':I['W1'][:,48:].sum(1),
 'B0_db2':B0.T@db2,'B_db2':B.T@db2,
 'B0_b2':B0.T@S['b2'],'B_b2':B.T@S['b2'],
 'B0_C_db3':B0.T@C.T@db3,'B_C_db3':B.T@C.T@db3,
 'B0_C0_db3':B0.T@C0.T@db3,
 'B_C_D_db4':B.T@C.T@D.T@db4,
 'dBnorm':np.linalg.norm(B-B0,axis=0),
 'Bnorm':np.linalg.norm(B,axis=0),
 'B0dB':np.sum(B0*(B-B0),axis=0),
}
names=list(features);X=np.column_stack(list(features.values()))
X=(X-X.mean(0))/X.std(0)
y=S['b1'];dy=y-I['b1']
print('individual correlations with bias / bias change')
for k,n in enumerate(names):
    print(n,np.corrcoef(X[g,k],y[g])[0,1],np.corrcoef(X[g,k],dy[g])[0,1])
records=[];preds=[]
for target in ['final','change']:
 yy=y if target=='final' else dy
 for nfeat in [1,2,3]:
  for cols in combinations(range(X.shape[1]),nfeat):
   for ridge in [.1,1,10]:
    XX=np.column_stack([np.ones(12),X[:,cols]])
    P=np.zeros(12)
    for j in g:
     gg=g[g!=j]
     penalty=np.diag([0]+[ridge]*nfeat)
     co=np.linalg.solve(XX[gg].T@XX[gg]+penalty,XX[gg].T@yy[gg])
     P[j]=XX[j]@co+(I['b1'][j] if target=='change' else 0)
    score=np.mean((P[g]-y[g])**2)
    records.append((score,target,cols,ridge));preds.append(P)
order=np.argsort([r[0] for r in records])
print('best bias models')
for ix in order[:15]:
    r=records[ix];print(r[0],r[1],[names[k] for k in r[2]],r[3])
ix=order[0];r=records[ix]
XX=np.column_stack([np.ones(12),X[:,r[2]]]);yy=y if r[1]=='final' else dy
co=np.linalg.solve(XX[g].T@XX[g]+np.diag([0]+[r[3]]*len(r[2])),XX[g].T@yy[g])
p=XX@co+(I['b1'] if r[1]=='change' else 0)
print('best held-out biases',np.column_stack([g,y[g],preds[ix][g]]))
print('best missing-bias estimates',p[bad])
np.savez('/work/bias_features.npz',X=X,y=y,dy=dy)
np.save('/work/bias_names.npy',np.array(names))
np.save('/work/bias_records.npy',np.array(records,dtype=object),allow_pickle=True)
np.save('/work/bias_predictions.npy',np.array(preds))
