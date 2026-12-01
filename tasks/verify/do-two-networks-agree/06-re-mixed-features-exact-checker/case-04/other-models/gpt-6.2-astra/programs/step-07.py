# WHY: Globally maximize each unmatched concave layer-two pre-activation by LP, retaining the optimal witnesses and identifying feasible positive gates.
import numpy as np,pickle
from scipy.optimize import linprog
from scipy.sparse import hstack,csr_matrix,eye
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb')); C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
gg=sorted(groups('a',1))
T=np.array([[rep[(1,g)].get((0,i),0) for i in range(16)] for g in gg])
q=np.array([rep[(1,g)].get((-1,0),0) for g in gg])
M=hstack([csr_matrix(T),-eye(len(gg))],format='csr')
bounds=[(-1,1)]*16+[(0,None)]*len(gg)
a,b=groups('a',2),groups('b',2)
ga,gb=sorted(a-b),sorted(b-a)
def weights(g):
    return np.array([-rep[(2,g)][(1,j)] for j in gg])
A,B=np.array([weights(g) for g in ga]),np.array([weights(g) for g in gb])
cos=(A/np.linalg.norm(A,axis=1)[:,None])@(B/np.linalg.norm(B,axis=1)[:,None]).T
pairs={g:gb[j] for g,j in zip(ga,cos.argmax(axis=1))}
assert len(set(pairs.values()))==len(ga)==len(gb)
mx={}; xlp={}
for g in ga+gb:
    w=weights(g); assert min(w)>0
    res=linprog(np.r_[np.zeros(16),w],A_ub=M,b_ub=-q,bounds=bounds,method='highs')
    assert res.success,res.message
    mx[g]=rep[(2,g)].get((-1,0),0)-res.fun
    xlp[g]=res.x[:16]
print('maxima of unshared groups, quantiles:',np.percentile(list(mx.values()),[0,5,25,50,75,90,95,99,100]))
print('pairs with positive LP maximum in either net',sum(max(mx[g],mx[j])>1e-6 for g,j in pairs.items()))
print('top pairs: group A, LP max A, group B, LP max B')
for g,j in sorted(pairs.items(),key=lambda p:-max(mx[g] for g in p))[:30]:
    print(g,round(mx[g],3),j,round(mx[j],3))
pickle.dump((pairs,mx,xlp),open('/work/lp2.pkl','wb'))
