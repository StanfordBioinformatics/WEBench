# WHY: Convert the optimized coefficient factorization into actual convolution/fc1 weights and inspect numerical scale.
import numpy as np
from scipy.special import ndtr
D=np.load('/work/source_weights.npz')
G=np.load('/work/tensor_geometry.npz')
runs=[np.load('/work/tensor_seed'+str(s)+'.npz') for s in [5,19,41]]
best=min(runs,key=lambda x:float(x['loss']))
U=best['U']
t=best['t']
Fnew=best['Fnew']
q=U@G['Ei'][:,:U.shape[1]].T
sigma=np.sqrt(D['bn6_var'].astype(float)+1e-5)
P=D['conv6_w'].astype(float).reshape(128,-1)/sigma[:,None]
centerb=(D['conv6_b']-D['bn6_mean'])/sigma
Anew=q@P
bnew=q@centerb+t
moment0=lambda z:np.exp(-z*z/2)/np.sqrt(2*np.pi)+z*ndtr(z)
oldconstant=G['F']@moment0(G['t'])
newconstant=Fnew@moment0(t)
fc1_b=D['fc1_b'].astype(float)+oldconstant-newconstant
candidate=dict(conv6_w=Anew.reshape(24,128,7,1),conv6_b=bnew,
               fc1_w=Fnew,fc1_b=fc1_b)
np.savez('/work/tensor_candidate.npz',**{k:np.asarray(v,dtype=np.float64) for k,v in candidate.items()})
for name,value in candidate.items():
    print(name,'norm',np.linalg.norm(value),'range',value.min(),value.max())
print('constant correction norm',np.linalg.norm(oldconstant-newconstant))
print('coefficient q norms',np.quantile(np.linalg.norm(q,axis=1),[0,.25,.5,.75,1]))
print('q max entry',np.max(np.abs(q)),'q row sum quantiles',np.quantile(q.sum(1),[0,.25,.5,.75,1]))
# Exact affine coefficient residuals, not outputs on inputs.
gamma=D['bn6_gamma'].astype(float)
oldlinear=(D['fc1_w']*gamma[None,:]*ndtr(G['t'])[None,:])@P
newlinear=(Fnew*ndtr(t)[None,:])@Anew
print('unweighted physical first-order coefficient relative residual',
      np.linalg.norm(oldlinear-newlinear)/np.linalg.norm(oldlinear))
np.savez('/work/initial_factor.npz',q=q,t=t,Fnew=Fnew,fc1_b=fc1_b)
