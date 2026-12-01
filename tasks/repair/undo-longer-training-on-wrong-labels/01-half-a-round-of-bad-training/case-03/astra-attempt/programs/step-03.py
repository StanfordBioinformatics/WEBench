# WHY: Fit weight-only statistical decompositions of fc1 row means, separating merge contrasts from class-symmetric structure.
import numpy as np
from scipy.optimize import least_squares
A=W['fc1_w']; B=W['fc2_w']; a=W['fc1_b']
m=A.mean(1)
Bc=B-B.mean(1,keepdims=True)
D=np.stack([3*Bc[t]-Bc[s].sum(0) for s,t in [([0,5,8],3),([4,9,11],10)]],1)
sym=np.stack([Bc.mean(0),np.linalg.norm(Bc,axis=0),Bc.max(0),
              np.maximum(Bc,0).sum(0),np.linalg.norm(A-A.mean(1,keepdims=True),axis=1)],1)
names=['Bmean','Bnorm','Bmax','Bpositive','Acenter_norm']
models={}
for inds in [[],[0],[1],[2],[3],[4],[0,1],[0,2],[0,1,4]]:
    C=np.column_stack([np.ones(128),sym[:,inds],D])
    coef=np.linalg.lstsq(C,m,rcond=None)[0]
    resid=m-C@coef
    print([names[i] for i in inds], 'merge coeff',np.round(coef[-2:],6),
          'residual std',round(resid.std(),6),'other coeff',np.round(coef[:-2],5))
    models[str(inds)]=coef
print('nonlinear contrast models')
Dc=D.sum(1)
for width in [.15,.3,.5,1,2,100]:
    t=width*np.tanh(Dc/width)
    C=np.column_stack([np.ones(128),sym[:,0],sym[:,1],t])
    coef=np.linalg.lstsq(C,m,rcond=None)[0]
    r=m-C@coef
    print('width',width,'amplitude',coef[-1], 'shift std',np.std(coef[-1]*t),
          'resid',r.std(),'robust coeff',
          least_squares(lambda v:C@v-m,coef,loss='soft_l1',f_scale=.008).x[-1])
print('Second-layer statistics by fine-tune role')
for name,ix in [('removed',[0,4,5,8,9,11]),('targets',[3,10]),('unaffected',[1,2,6,7])]:
    bb=B[ix]
    print(name,'mean',bb.mean(),'avg_rowstd',bb.std(1).mean(),
          'avg_rowquantiles',np.round(np.quantile(bb,[.05,.1,.25,.5,.75,.9,.95],axis=1).mean(1),5),
          'biasmean',W['fc2_b'][ix].mean())
print('Linear weight contractions B@D')
print(np.round(B@D,4))
np.savez('/work/weight_model_inputs.npz',mean=m,D=D,sym=sym)
