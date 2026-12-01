# WHY: Globally maximize special second-layer preactivations using exact hinge-sign enumeration and LP bounds, not input evaluation.
import numpy as np, pickle, itertools, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
K=s['K']; d=len(K); A=K[:,:12]; b=K[:,12]
# h_g >= 0 and h_g >= K_g[x,1]; negative hinge coefficients force equality at a maximum.
base=hstack([csr_matrix(A),-eye(d)],format='csr')
bounds=list(zip(W['lo'],W['hi']))+[(0,None)]*d
results={}
start=time.time()
for j in s['special']:
    pos=np.flatnonzero(s['D'][j]>0)
    best=-np.inf; bestdata=None; uppers=[]
    for mask in itertools.product([0,1],repeat=len(pos)):
        affine=s['T'][j].copy()
        rows=[]; rhs=[]
        for g,active in zip(pos,mask):
            if active:
                affine+=s['D'][j,g]*K[g]
                rows.append(-A[g]); rhs.append(b[g])
            else:
                rows.append(A[g]); rhs.append(-b[g])
        coeff=s['D'][j].copy(); coeff[pos]=0
        c=-np.r_[affine[:12],coeff]
        extra=hstack([csr_matrix(np.array(rows).reshape(-1,12)),csr_matrix((len(rows),d))],format='csr')
        aub=vstack([base,extra],format='csr')
        bub=np.r_[-b,rhs]
        r=linprog(c,A_ub=aub,b_ub=bub,bounds=bounds,method='highs')
        if r.success:
            val=-r.fun+affine[12]
            uppers.append(val)
            if val>best:
                best=val
                bestdata=dict(mask=mask,solution=r.x,dual=r.ineqlin.marginals,
                              lower=r.lower.marginals,upper=r.upper.marginals,
                              affine=affine,coeff=coeff)
        elif r.status!=2:
            print('SOLVER STATUS',j,mask,r.status,r.message)
    results[int(j)]=dict(maximum=best,bestdata=bestdata,all_maxima=uppers)
    print('row',int(j),'global max',best,'patterns',2**len(pos),'feasible',len(uppers),'elapsed',round(time.time()-start,2),flush=True)
v=W['W2'][:,129]*s['scales'][129]+W['W2'][:,198]*s['scales'][198]
print('pair 129 198 surviving rows',[(int(j),v[j]) for j in np.flatnonzero(v)])
with open('/work/special_lp.pkl','wb') as f: pickle.dump(results,f)
