# WHY: Refine the anatomical gate using weight-only constraints and choose routing neurons using output-weight margins and parameter norms.
import numpy as np, itertools
from scipy.ndimage import gaussian_filter
from scipy.optimize import lsq_linear, linprog
z=np.load('/work/source_weights.npz')
A=z['W1']; B=z['W2']; C=z['W3']
ks=np.load('/work/gate_spatial_kernels.npz')
As=gaussian_filter(A.reshape(128,28,28),(0,2.,2.)).reshape(128,784)
sg=np.full(128,-1.); sg[[0,51,57,104,117,119]]=1.
dirs={}
for name in ks.files:
    k=gaussian_filter(ks[name],2.).ravel()
    lhs=np.vstack([As.T*sg,np.sqrt(.04)*np.diag(np.linalg.norm(A,axis=1))])
    rhs=np.r_[k,np.zeros(128)]
    v=lsq_linear(lhs,rhs,bounds=(0,np.inf),tol=1e-12).x*sg
    dirs[name]=v
    print(name,"weight residual",round(np.linalg.norm(As.T@v-k)/np.linalg.norm(k),3),
          "norm",round(np.linalg.norm(v),4),
          "core positive",np.round(v[[0,51,57,104,117,119]],5))
    print("negative",[(int(i),round(float(v[i]),5)) for i in np.argsort(v)[:15]])
np.savez('/work/gate_core_directions.npz',**dirs)
# Search exclusively over weight-derived routing margins, never over network behavior.
impact=np.linalg.norm(C-C.mean(0),axis=0)*np.linalg.norm(B,axis=1)
eligible=np.where((C[5]-C[7]>0.025)&(C[5]>0))[0]
pool=eligible[np.argsort(impact[eligible])[:18]]
others=np.array([0,1,2,3,4,6,7,8,9])
best=[]
for ids in itertools.combinations(pool,4):
    ids=np.array(ids)
    margins=C[5,ids][None,:]-C[others[:,None],ids]
    # alpha>=0, sum alpha=1; maximize the smallest target-vs-other coefficient.
    lp=linprog([0,0,0,0,-1],A_ub=np.c_[-margins,np.ones(9)],b_ub=np.zeros(9),
               A_eq=[[1,1,1,1,0]],b_eq=[1],bounds=[(0,None)]*4+[(None,None)],method='highs')
    if lp.success and lp.x[4]>0:
        score=lp.x[4]/np.sum(impact[ids])
        best.append((score,ids,lp.x[:4],lp.x[4],np.sum(impact[ids])))
best.sort(key=lambda a:-a[0])
print("routing pool",pool)
for score,ids,alpha,m,cost in best[:12]:
    print("ids",ids,"alpha",np.round(alpha,3),"margin",round(m,4),"impact",round(cost,3),"score",round(score,4))
np.savez('/work/routing_weight_choice.npz',ids=best[0][1],alpha=best[0][2])
