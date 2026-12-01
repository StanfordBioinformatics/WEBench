# WHY: Estimate low-rank reverse-training corrections using only weight Grams and the known label map, with non-negative coefficient constraints.
import numpy as np
from scipy.optimize import minimize
D=np.load('/work/source_weights.npz')
A=D['fc1_w']; B=D['fc2_w']
S=[2,5,7,9,10,11]; T=[8,4,8,4,8,4]
F=D['conv6_w'].reshape(128,-1); Fn=F/np.linalg.norm(F,axis=1,keepdims=True)
base=(B[T]-B[S]).T
base-=base.mean(0,keepdims=True)
mask=1-np.eye(128)
Qs={'raw':.98*(F@F.T),'norm':.434*(Fn@Fn.T)}
np.set_printoptions(precision=5,suppress=True,linewidth=160)
out={}
for typ in ['linear','adam']:
    L=base.copy()
    if typ=='adam':
        # Rowwise RMS normalization approximates Adam's scale invariance.
        L/=np.sqrt(np.mean(L**2,axis=1,keepdims=True)+.04**2)
        L-=L.mean(0,keepdims=True)
    L/=np.linalg.norm(L,axis=0,keepdims=True)
    for nm,Q in Qs.items():
        for lam in [0,2,6,16]:
            def fun(x):
                X=x.reshape(6,128)
                delta=-L@X
                Z=A+delta
                E=(Z.T@Z-Q)*mask
                val=np.sum(E*E)+lam*np.sum(delta*delta)
                grad=-4*L.T@Z@E-2*lam*L.T@delta
                return val,grad.ravel()
            res=minimize(fun,np.zeros(6*128),jac=True,method='L-BFGS-B',
                         bounds=[(0,None)]*(6*128),
                         options={'maxiter':1200,'ftol':1e-12,'gtol':1e-7,'maxls':30})
            X=res.x.reshape(6,128); delta=-L@X
            key=f'{typ}_{nm}_{lam}'
            out[key]=delta
            print(key,'ok',res.success,'delta norm',np.linalg.norm(delta),'mean part',np.linalg.norm(delta.mean(1))*np.sqrt(128),
                  'column right smoothness',np.std(X)/max(np.mean(X),1e-12),'unaffected product',np.linalg.norm(B[[0,1,3,6]]@delta),
                  'gram loss',np.sum(((A+delta).T@(A+delta)-Q)**2*mask))
            print('  right coefficients mean',X.mean(1),'positive fraction',np.mean(X>1e-7,axis=1))
np.savez('/work/constrained_gram_edits.npz',**out)
