# WHY: Reduce reconstruction error between weight tensors with bounded local least squares; no outputs or activations enter the objective.
from pathlib import Path
src=Path('/work/foldprune.py').read_text()
a=src.index('def sparse_weight_map(')
b=src.index('def cone_metric',a)
new=r'''
def sparse_weight_map(F,Fnew,primary,nnear=6,ridge=.04):
    from scipy.optimize import minimize
    n=len(F);k=len(Fnew)
    scale=np.maximum(np.linalg.norm(F,axis=1),1e-10)
    Q=F/scale[:,None]
    norms=np.maximum(np.linalg.norm(Fnew,axis=1),1e-10)
    Qnew=Fnew/norms[:,None]
    sim=Q@Qnew.T
    P=np.zeros((n,k));negative_mass=[]
    for i in range(n):
        order=np.argsort(-sim[i]);inds=[int(primary[i])]
        cutoff=max(.45,sim[i,primary[i]]-.22)
        for j in order:
            if j not in inds and sim[i,j]>=cutoff:inds.append(int(j))
            if len(inds)==nnear:break
        V=Qnew[inds];nloc=len(inds)
        A=V@V.T+ridge*np.eye(nloc)
        z=V@Q[i];z[0]+=ridge
        x0=np.zeros(nloc);x0[0]=1
        if nloc>1:
            result=minimize(lambda x:.5*x@A@x-z@x,x0,jac=lambda x:A@x-z,
                method='SLSQP',bounds=[(-.2,1.4)]*nloc,
                constraints=[{'type':'eq','fun':lambda x:x.sum()-1,
                              'jac':lambda x:np.ones_like(x)}],
                options={'ftol':1e-11,'maxiter':100})
            x=result.x if result.success else x0
        else:x=x0
        P[i,inds]=scale[i]*x/norms[inds]
        negative_mass.append(-np.minimum(x,0).sum())
    print("local affine negative coefficient mass",np.round(np.quantile(negative_mass,[0,.5,.9,1]),3))
    return P

'''
src=src[:a]+new+src[b:]
src=src.replace('if k==48:\n        keep=', 'if k in (32,48):\n        keep=')
Path('/work/foldaffine.py').write_text(src)
import sys,numpy as np
sys.path.insert(0,'/work')
import foldaffine as F
S=np.load('/work/sources.npz')
E,I=F.build_early(S)
np.savez('/work/early_affine.npz',**E,**{'imp_'+k:v for k,v in I.items()})
F.build_rest(S,E,I,'/work/fold_affine.npz')
