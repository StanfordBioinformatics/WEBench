# WHY: Identify structured coefficient differences between symbolic layer-two affine forms in the shared first-layer basis.
import numpy as np,pickle
from collections import Counter
reps,intervals,diff=pickle.load(open('/work/analysis.pkl','rb')); cert=np.load('/work/cert.npz')
def groups(n,l): return set(cert[f'{n}_group'][l-1,cert[f'{n}_kind'][l-1]==2].astype(int))
rows=[]
for (l,g),v in reps.items():
    if l!=1: continue
    c=v.get((-1,0),0); vec=tuple(v.get((0,i),0) for i in range(16)); r=sum(map(abs,vec))
    rows.append(((c+r)/r,g,c,r,vec))
print('tightest positive domains of first-layer groups, U/r, group, c, r, coeffs:')
for z in sorted(rows)[:15]: print(z)
keys=[(-1,0)]+[(0,i) for i in range(16)]+[(1,i) for i in range(190)]
def mat(gs):
    return np.array([[reps[(2,g)].get(k,0) for k in keys] for g in gs])
a,b=groups('a',2),groups('b',2)
ga,gb=sorted(a-b),sorted(b-a)
A,B=mat(ga),mat(gb)
print('nnz A & B stats',*[np.percentile(np.count_nonzero(M,axis=1),[0,10,50,90,100]) for M in (A,B)])
print('example group rep',list(reps[(2,ga[0])].items())[:40])
# Cosine similarity of just the first-layer group coefficients for initial pairing.
As,Bs=A[:,17:],B[:,17:]
cos=(As/np.linalg.norm(As,axis=1)[:,None])@(Bs/np.linalg.norm(Bs,axis=1)[:,None]).T
best=cos.argmax(axis=1)
print('best cos quantiles',np.percentile(cos.max(axis=1),[0,5,25,50,75,95,100]),'unique matches',len(set(best)))
from fractions import Fraction as F
cntdiff=Counter(); nh=Counter()
for i,j in enumerate(best):
    counter=Counter(F(int(x),int(y)) for x,y in zip(A[i],B[j]) if x and y)
    if not counter: continue
    s,it=counter.most_common(1)[0]
    inds=np.nonzero(A[i]*s.denominator != B[j]*s.numerator)[0]
    nh[len(inds)]+=1
    cntdiff.update(keys[k] for k in inds)
    if i<12:
        print('pair',ga[i],gb[j],round(cos[i,j],5),'modal ratio',s,it,'num differing',len(inds),'which', [keys[k] for k in inds[:15]])
print('num diff hist',nh)
print('most frequent diff terms',cntdiff.most_common(35))
