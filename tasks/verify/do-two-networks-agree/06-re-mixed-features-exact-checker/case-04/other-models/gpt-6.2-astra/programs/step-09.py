# WHY: Compare downstream symbolic coefficient rows under the hypothesized layer-two pairing and quantify the weights on paths from unmatched gates to the output.
import numpy as np,pickle
from collections import Counter
from math import gcd
from fractions import Fraction as Q
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb'))
pairs,mx,xlp=pickle.load(open('/work/lp2.pkl','rb'))
terms,rat,ov=pickle.load(open('/work/overlap.pkl','rb'))
C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
inv={b:a for a,b in pairs.items()}
G3=sorted(groups('a',3)); GB=sorted(groups('b',3))
index={}; p3={}
for g in G3+GB:
    v=rep[(3,g)]; vm={(l,inv.get(k,k) if l==2 else k):a for (l,k),a in v.items()}
    assert len(vm)==len(v)
    key=tuple(sorted(vm.items()))
    if g in G3: index[key]=g
    elif key in index: p3[index[key]]=g
print('exact matched third-layer forms after layer-2 identification:',len(p3),'of',len(G3),len(GB))
print('non-cancelling matched third-layer readouts',sum(diff.get((3,g),0)+diff.get((3,j),0)!=0 for g,j in p3.items()))
ga=sorted(pairs)
R=np.array([[rep[(3,g)].get((2,a),0) for a in ga] for g in G3])
d=np.array([float(diff.get((2,a),0)) for a in ga])
wo=np.array([float(diff.get((3,g),0)) for g in G3])
P=R*wo[:,None]
print('coefficients from layer 2 discrepancies to layer 3 normalized preacts',np.percentile(R,[0,5,25,50,75,95,100]))
print('linear part d',np.percentile(d,[0,5,25,50,75,95,100]),'bounds and mid of layer 2 group gains (any layer 3 signs)')
for val in (d+np.minimum(P,0).sum(0),d+P.sum(0)/2,d+np.maximum(P,0).sum(0)):
    print(np.percentile(val,[0,5,25,50,75,95,100]))
print('difference magnitudes of changed A vs paired B weights (counts)')
print(Counter(rep[(2,a)][(1,k)]-rep[(2,b)][(1,k)] for a,b in pairs.items() for k in terms[a]))
print('large midpoint gains (group, mid, changed terms and deltas)')
mid=d+P.sum(0)/2
for i in np.argsort(-abs(mid))[:15]:
    a=ga[i]; b=pairs[a]
    print(a,mid[i],[(k,rep[(2,a)][(1,k)]-rep[(2,b)][(1,k)]) for k in terms[a]])
pickle.dump((G3,p3,ga,R,d,wo),open('/work/path.pkl','wb'))
