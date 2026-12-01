# WHY: Finalize the weight-tensor factorization and export exactly the four required float64 arrays.
import numpy as np,sys,json
sys.path.insert(0,'/work')
from padded_decompose import optimize
z=np.load('/work/downstream_alt41.npz')['z']
z,out=optimize(z,tag='final_degree20',degree=20,maxiter=400,downstream_metric=True)
D=np.load('/work/source_weights.npz')
G=np.load('/work/padded_geometry.npz')
q=out['U']@G['Ei'].T
sigma=np.sqrt(D['bn6_var'].astype(np.float64)+1e-5)
P=D['conv6_w'].astype(np.float64).reshape(128,-1)/sigma[:,None]
centerb=(D['conv6_b'].astype(np.float64)-D['bn6_mean'].astype(np.float64))/sigma
answer={
    'conv6_w':(q@P).reshape(24,128,7,1),
    'conv6_b':q@centerb+out['t'],
    'fc1_w':out['Fnew'],
    'fc1_b':D['fc1_b'].astype(np.float64)+out['const_correction']
}
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
for k,v in answer.items():
    assert np.isfinite(v).all() and np.max(np.abs(v))<=1e6
    print(k,'shape',v.shape,'dtype',v.dtype,'max magnitude',float(np.max(np.abs(v))))
np.savez('/work/answer.npz',**answer)
print('final relative weight-tensor residual',out['loss']/out['total'])
print('No networks or photographs were evaluated.')
