# WHY: Obtain box witnesses from global LP optima for individual layer-two pair discrepancies, and prioritize them by weight-only downstream path coefficients.
import numpy as np,pickle,itertools
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix,eye
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
terms,rat,ov=pickle.load(open('/work/overlap.pkl','rb'))
G3,p3,ga,R,d,wo=pickle.load(open('/work/path.pkl','rb'))
G=sorted(k for l,k in rep if l==1)
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in G])
q=np.array([rep[(1,g)].get((-1,0),0) for g in G])
M=hstack([csr_matrix(T),-eye(len(G)),csr_matrix((len(G),1))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(G)+[(None,None)]
obj=np.r_[np.zeros(16+len(G)),-1]
pairmax={}; pairpt={}
for g in ga:
    j=pairs[g]
    a=-np.array([rep[(2,g)][(1,k)] for k in G])
    c=rep[(2,g)][(-1,0)]
    delta=np.array([rep[(2,g)][(1,k)]-rep[(2,j)][(1,k)] for k in G])
    assert delta.min()>=0
    gate=csr_matrix(np.r_[np.zeros(16),a,1])
    m1=vstack([M,gate],format='csr')
    best=0
    for mask in itertools.chain.from_iterable(itertools.combinations(terms[g],r) for r in range(1,len(terms[g])+1)):
        idx=list(mask)
        lin=delta[idx]@T[idx]
        const=delta[idx]@q[idx]
        m2=vstack([m1,csr_matrix(np.r_[-lin,np.zeros(len(G)),1])],format='csr')
        res=linprog(obj,A_ub=m2,b_ub=np.r_[-q,c,const],bounds=bounds)
        assert res.success
        if -res.fun>best:
            best=-res.fun
            pairpt[g]=res.x[:16].copy()
    pairmax[g]=best
mid=d+(R*wo[:,None]).sum(axis=0)*0.5
pr=np.abs(mid)*np.array([pairmax[g] for g in ga])
order=np.argsort(-pr)
print('LP maximal pair gap quantiles',np.percentile(list(pairmax.values()),[0,25,50,75,95,100]))
print('top by absolute path midpoint times pair gap (group, LP gap, midpoint, product)')
for i in order[:24]:
    print(ga[i],round(pairmax[ga[i]],4),round(mid[i],5),round(pr[i],4))
pickle.dump((pairpt,pairmax,[ga[i] for i in order]),open('/work/maxgap.pkl','wb'))
xs=np.array([pairpt[ga[i]] for i in order[:8]])
assert np.isfinite(xs).all() and abs(xs).max()<=1
np.save('/work/top_gap_pts.npy',xs)
