# WHY: Turn LP duals into conservative dyadic upper-bound certificates for the three inactive units.
import numpy as np, pickle, itertools
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack, eye
with open('/work/reduced.pkl','rb') as f: s=pickle.load(f)
K=s['K']; A=K[:,:12]; b=K[:,12]; d=len(K)
base=hstack([csr_matrix(A),-eye(d)],format='csr')
vl=np.r_[W['lo'],np.zeros(d)]
vu=np.r_[W['hi'],np.maximum(s['U'],0)]
bounds=list(zip(vl,vu))
cert={}
for j in [365,975,1186]:
    pos=np.flatnonzero(s['D'][j]>0)
    certified=[]
    for mask in itertools.product([0,1],repeat=len(pos)):
        affine=s['T'][j].copy(); rows=[]; rhs=[]
        for g,active in zip(pos,mask):
            if active:
                affine+=s['D'][j,g]*K[g]
                rows.append(-A[g]); rhs.append(b[g])
            else:
                rows.append(A[g]); rhs.append(-b[g])
        coeff=s['D'][j].copy(); coeff[pos]=0
        q=np.r_[affine[:12],coeff]
        extra=hstack([csr_matrix(np.array(rows).reshape(-1,12)),csr_matrix((len(rows),d))],format='csr')
        M=vstack([base,extra],format='csr'); v=np.r_[-b,rhs]
        r=linprog(-q,A_ub=M,b_ub=v,bounds=bounds,method='highs')
        assert r.success
        lam=np.rint(np.maximum(-r.ineqlin.marginals,0)*2**20)/2**20
        residual=q-M.T@lam
        # Valid for every feasible point, even if rounded multipliers leave residuals.
        upper=affine[12]+lam@v+np.maximum(residual*vl,residual*vu).sum()
        assert upper<0
        certified.append((mask,float(upper),lam))
    cert[j]=certified
    print('unit',1536+j,'certified global upper bound',max(z[1] for z in certified),'pieces',len(certified))
for name in ['W1','b1','W2','b2','W3']:
    a=W[name]; scale=1
    while not np.all(a*scale==np.rint(a*scale)): scale*=2
    print(name,'integer denominator',scale,'scaled max',np.abs(a*scale).max())
with open('/work/dead_certificates.pkl','wb') as f: pickle.dump(cert,f)
