# WHY: Assemble the repaired rows from weight-only validated estimators, preserving every unflagged source value exactly.
import numpy as np, ast, json
from scipy.fft import dct,idct
from scipy.optimize import minimize
z=np.load('/work/source.npz');good=np.load('/work/good.npy');bad=np.load('/work/bad.npy')
C=dct(z['W1'].reshape(12,2,48),axis=-1,norm='ortho')
Y=np.c_[C[:,:,0],z['b1']]
files={
 'forward':'/work/forward_dc_cv.npz',
 'gradient':'/work/gradient_dc_cv.npz',
 'dual':'/work/dual_dc_models.npz',
 'direct':'/work/dc_models.npz',
 'initpath':'/work/initpath_dc_cv.npz',
 'middle':'/work/initial_middle_dc_cv.npz',
 'update':'/work/update_bias_cv.npz'}
loaded={k:np.load(v) for k,v in files.items()}
def family(label,key,out,count=5,predicate=None):
    a=loaded[key]
    losses=a['mse'] if a['mse'].ndim==1 else a['mse'][:,out]
    ids=np.arange(len(losses))
    if predicate is not None:
        ids=np.array([j for j in ids if predicate(str(a['names'][j]))],dtype=int)
    ids=ids[np.argsort(np.nan_to_num(losses[ids],nan=np.inf))[:count]]
    if a['mse'].ndim==1:
        loo=a['loo'][ids].mean(axis=0);pred=a['pred'][ids].mean(axis=0)
    else:
        loo=a['loo'][ids,:,out].mean(axis=0);pred=a['pred'][ids,:,out].mean(axis=0)
    return label,loo,pred,[str(a['names'][j]) for j in ids]
groups=[
 [family('forward templates','forward',0,8),
  family('update deconvolution','gradient',0,4),
  family('dual templates','dual',0,6),
  family('initial-path inverse','initpath',0,6)],
 [family('delta templates','direct',1,10),
  family('inhibitory templates','initpath',1,8),
  family('forward templates','forward',1,5,lambda s: 'path/average' in s or 'centerT' in s or 'path/final' in s),
  family('update deconvolution','gradient',1,4),
  family('initial-middle templates','middle',1,5)],
 [family('initial-middle templates','middle',2,6),
  family('inhibitory delta templates','direct',2,10),
  family('initial-path templates','initpath',2,5,lambda s:"'positive', 'negative'" in s),
  family('bias update reciprocity','update',2,5)]
]
repair=np.zeros((3,3));dc_loo=np.zeros((len(good),3));metadata={}
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for out,group in enumerate(groups):
    P=np.stack([v[1] for v in group],axis=1)
    PB=np.stack([v[2] for v in group],axis=1)
    E=P-Y[good,out,None]
    cov=E.T@E/len(good)
    # Fixed covariance regularization discourages unstable, concentrated stacking.
    risk=cov+.25*np.diag(np.diag(cov))
    n=len(group)
    opt=minimize(lambda w:w@risk@w,np.ones(n)/n,jac=lambda w:2*risk@w,
                 constraints=[{'type':'eq','fun':lambda w:w.sum()-1,'jac':lambda w:np.ones(n)}],
                 bounds=[(0,1)]*n,method='SLSQP',options={'ftol':1e-13,'maxiter':1000})
    weights=opt.x
    repair[:,out]=PB@weights;dc_loo[:,out]=P@weights
    print('Output',out,'family weights',[(g[0],float(w)) for g,w in zip(group,weights)])
    print('Family RMSE',np.sqrt(np.diag(cov)),'ensemble RMSE',np.sqrt(np.mean((P@weights-Y[good,out])**2)))
    print('Repair values for units',bad,repair[:,out])
    metadata[str(out)]={'families':[g[0] for g in group],'weights':weights.tolist(),
                        'estimators':[g[3] for g in group]}
# Temporal ensemble: independently constructed weight-kernel corrections to the spectral baseline.
cv=np.load('/work/initpath_temporal_cv.npz')
f=np.load('/work/initpath_temporal_features.npz')
basefile=np.load('/work/residual_base.npz');base=basefile['base'];E=basefile['E']
ids=np.argsort(cv['scores'])[:12]
temporal=[];temporal_loo=[]
for ix in ids:
    name,remove,whitening,alpha,strength=ast.literal_eval(str(cv['names'][ix]))
    F=f[name];F=F-F.mean(axis=0)
    U,s,V=np.linalg.svd(F,full_matrices=False)
    ff=U[:,remove:]*s[None,remove:]**(1-whitening)
    K=ff@ff.T;K/=np.trace(K)/12
    coeff=np.linalg.solve(K[np.ix_(good,good)]+alpha*np.eye(len(good)),E)
    P=base+strength*(K[:,good]@coeff).reshape(12,2,48)
    temporal.append(P);temporal_loo.append(cv['preds'][ix])
P=np.mean(temporal,axis=0)
P[bad,:,0]=repair[:,:2]
A=z['W1'].copy();b=z['b1'].copy()
A[bad]=idct(P[bad],axis=-1,norm='ortho').reshape(3,96)
b[bad]=repair[:,2]
mask=np.zeros(12,dtype=np.float64);mask[bad]=1.
np.savez('/work/answer.npz',corrupt_mask=mask,W1=A.astype(np.float64),b1=b.astype(np.float64))
np.savez('/work/assembled_diagnostics.npz',repair=repair,dc_loo=dc_loo,
         temporal_loo=np.mean(temporal_loo,axis=0),temporal_predictions=P)
metadata['temporal_models']=[str(cv['names'][j]) for j in ids]
metadata['localization']=[3,8,11]
metadata['initialization_seed']=2086815890
with open('/work/repair_design.json','w') as out:json.dump(metadata,out,indent=2)
print('Repaired row norms',np.linalg.norm(A[bad],axis=1))
print('Repaired first six DCT coefficients',P[bad,:,:6])
print('Unflagged weights exactly preserved',np.array_equal(A[good],z['W1'][good]),np.array_equal(b[good],z['b1'][good]))
print('Saved /work/answer.npz')
