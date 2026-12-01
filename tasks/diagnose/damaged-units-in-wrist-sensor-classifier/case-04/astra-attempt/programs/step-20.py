# WHY: Compare cross-layer weight products along the initialization-to-trained parameter changes, using only held-out weight coefficients.
import numpy as np
from itertools import product
S=np.load('/work/source.npz');I=np.load('/work/init.npz')
g=np.array([0,1,3,4,5,7,8,9,11]);bad=np.array([2,6,10])
A=S['W1'];A0=I['W1']
Y=np.column_stack([A[:,:48].sum(1)/np.sqrt(48),A[:,48:].sum(1)/np.sqrt(48),S['b1']])
Zi=np.column_stack([A0[:,:48].sum(1),A0[:,48:].sum(1)])
Zi=(Zi-Zi.mean(0))/Zi.std(0)
Ki=Zi@Zi.T;Ki/=np.trace(Ki)/12
templates=[];specs=[]
for tb,ac,ad in product([-1,-.5,0,.5,1,1.5,2],[0,1,2],[-1,0,1,2]):
    B=I['W2']+tb*(S['W2']-I['W2'])
    C=S['W3']-ac*I['W3'];D=S['W4']-ad*I['W4'];D-=D.mean(0)
    T=D@C@B; T-=T.mean(1,keepdims=True)
    K=T.T@T;K/=np.trace(K)/12
    templates.append(K);specs.append((tb,ac,ad))
records=[];preds=[]
for ti,Kt in enumerate(templates):
  for mix,alpha in product([.03,.1,.3,1,3,10,30],[.0001,.001,.01,.1,1]):
    K=Kt+mix*Ki
    P=np.zeros((12,3))
    for j in g:
      gg=g[g!=j];n=len(gg)
      mat=np.block([[K[np.ix_(gg,gg)]+alpha*np.eye(n),np.ones((n,1))],[np.ones((1,n)),np.zeros((1,1))]])
      coef=np.linalg.solve(mat,np.vstack([Y[gg],np.zeros((1,3))]))
      P[j]=np.r_[K[j,gg],1]@coef
    err=P[g]-Y[g]
    records.append((np.mean(err[:,:2]**2),np.mean(err[:,0]**2),np.mean(err[:,1]**2),np.mean(err[:,2]**2),ti,mix,alpha))
    preds.append(P)
order=np.argsort([r[0] for r in records])
print('best DC weight reconstructions')
for ix in order[:20]:print(records[ix],specs[records[ix][4]])
best=order[0]
print('best model held-out predictions\n',np.column_stack([g,Y[g],preds[best][g]]))
print('best models: predicted missing DC and bias')
for ix in order[:5]:
    r=records[ix];Kt=templates[r[4]];K=Kt+r[5]*Ki
    mat=np.block([[K[np.ix_(g,g)]+r[6]*np.eye(9),np.ones((9,1))],[np.ones((1,9)),np.zeros((1,1))]])
    co=np.linalg.solve(mat,np.vstack([Y[g],np.zeros((1,3))]))
    print(specs[r[4]],np.column_stack([K[bad][:,g],np.ones(3)])@co)
np.savez('/work/path_kernel_data.npz',templates=np.array(templates),Ki=Ki,Y=Y)
np.save('/work/path_kernel_specs.npy',np.array(specs))
np.save('/work/path_kernel_records.npy',np.array(records))
np.save('/work/path_kernel_predictions.npy',np.array(preds))
