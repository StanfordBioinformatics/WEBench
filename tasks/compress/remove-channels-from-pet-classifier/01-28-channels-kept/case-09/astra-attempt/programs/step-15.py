# WHY: Compare local minima of the fixed weight-only objective, using source-filter and singular-vector initializations.
import sys, numpy as np, time
sys.path.insert(0,'/work')
from affine_tensor import AffineTensor
D=np.load('/work/tensor_source.npz'); M=np.load('/work/pool_metric.npz')
R=np.load('/work/path_metric.npz')['R']; Fw=R@D['F']
obj=AffineTensor(M['G'],M['B'],M['rh'],M['wh'],Fw)
base=AffineTensor(M['G'],M['B'],M['rh'],M['wh'],D['F'])
nrm=np.sqrt(np.diag(obj.root@obj.root))
T=obj.root/nrm[:,None]
inits=[]
# Greedy source-filter selection using residual weight-tensor inner products.
K=obj.Kss/nrm[:,None]/nrm[None,:]+obj.ridge*np.eye(128)
Y=Fw@(obj.Kss/nrm[None,:])
selected=[]
for i in range(28):
    score=np.sum(Y*Y,axis=0)/np.maximum(np.diag(K),1e-12)
    score[selected]=-np.inf
    j=int(np.argmax(score)); selected.append(j)
    v=K[:,j].copy(); den=K[j,j]
    Y-=Y[:,j,None]*(v/den)[None,:]
    K-=np.outer(v,v)/den
inits.append(('greedy',T[selected]@obj.invroot))
# Weighted spherical clustering of incoming weight vectors.
importance=nrm*np.linalg.norm(Fw,axis=0)
for seed in [11,23,47,83]:
    rng=np.random.default_rng(seed)
    ids=[int(rng.choice(128,p=importance/importance.sum()))]
    for j in range(1,28):
        dist=np.maximum(1-(T@T[ids].T).max(1),0)
        prob=dist**2*importance
        prob[ids]=0
        ids.append(int(rng.choice(128,p=prob/prob.sum())))
    Q=T[ids].copy()
    for it in range(60):
        labels=(T@Q.T).argmax(1)
        Qnew=Q.copy()
        for j in range(28):
            mask=labels==j
            if np.any(mask):
                row=(T[mask]*importance[mask,None]).sum(0)
                Qnew[j]=row/np.linalg.norm(row)
        if np.max(np.abs(Q-Qnew))<1e-9: break
        Q=Qnew
    inits.append((f'cluster_{seed}',Q@obj.invroot))
# Paired leading directions of the linear path-weight product.
_,_,vt=np.linalg.svd(Fw@obj.root,full_matrices=False)
rng=np.random.default_rng(123)
Q=np.concatenate([vt[:14],-vt[:14]],axis=0)
Q+=.03*rng.normal(size=(28,30))@vt[:30]/np.sqrt(30)
inits.append(('paired',Q@obj.invroot))
best=np.load('/work/affine_solution.npz')
bestloss=float(best['loss']); bestx=best['x'].copy(); bestname='previous'
records=[]
start=time.time()
for name,P0 in inits:
    t0=time.time()
    res=obj.optimize(P0,maxiter=700)
    loss=obj.calc(res.x,False)[0]
    records.append((name,loss,res.nit))
    print(name,'loss',loss,'iterations',res.nit,'seconds',time.time()-t0,flush=True)
    np.savez('/work/start_'+name+'.npz',x=res.x,P=obj.getP(res.x)[0],loss=loss)
    if loss<bestloss:
        bestloss=loss; bestx=res.x.copy(); bestname=name
P,C,fb=base.export(bestx,D['A'],D['b'],D['fb'],'/work/answer.npz')
np.savez('/work/final_solution.npz',x=bestx,P=P,C=C,loss=bestloss,name=bestname)
print('chosen',bestname,'weighted tensor residual',bestloss,'relative',bestloss/obj.total)
print('unweighted relative residual',base.calc(bestx,False)[0]/base.total)
print('total seconds',time.time()-start)
print('mixing norms',np.quantile(np.linalg.norm(P,axis=1),[0,.5,1]))
print('centered biases',np.quantile(P@D['beta'],[0,.5,1]))
print('fc1 output column norms',np.quantile(np.linalg.norm(C,axis=0),[0,.5,1]))
