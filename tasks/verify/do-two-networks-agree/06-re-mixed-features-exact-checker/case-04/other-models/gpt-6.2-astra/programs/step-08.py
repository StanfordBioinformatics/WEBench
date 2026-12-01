# WHY: Test global feasibility of a positive unmatched gate overlapping a first-layer term that distinguishes it from its partner.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import hstack,vstack,csr_matrix,eye
from fractions import Fraction as Q
from collections import Counter
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
G=sorted(k for l,k in rep if l==1)
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in G])
q=np.array([rep[(1,g)].get((-1,0),0) for g in G])
M=hstack([csr_matrix(T),-eye(len(G))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(G)
c=lambda g:rep[(2,g)][(-1,0)]
w=lambda g:np.array([-rep[(2,g)][(1,j)] for j in G])
ov={}; ratios={}; terms={}
for g,j in pairs.items():
    a,b=w(g),w(j)
    s=Q(c(g),c(j)); ratios[g]=s
    changed=np.nonzero(a*s.denominator!=b*s.numerator)[0].tolist()
    assert len(changed)<=4
    terms[g]=changed
    for k in changed:
        m2=vstack([M,csr_matrix(np.r_[-T[k],np.zeros(len(G))])],format='csr')
        rhs=np.r_[-q,q[k]]
        for h in (g,j):
            res=linprog(np.r_[np.zeros(16),w(h)],A_ub=m2,b_ub=rhs,bounds=bounds)
            assert res.success
            ov[(g,h,k)]=c(h)-res.fun
print('ratios',Counter(ratios.values()))
print('overlap LP max quantiles',np.percentile(list(ov.values()),[0,10,50,90,95,99,100]))
candidates=[(key,v) for key,v in ov.items() if v>1e-6]
print('positive overlap constraints',len(candidates),'pairs',len(set(key[0] for key,v in candidates)))
print('largest overlaps (A group, considered group, changed first-layer term):')
print(sorted(candidates,key=lambda p:-p[1])[:40])
pickle.dump((terms,ratios,ov),open('/work/overlap.pkl','wb'))
