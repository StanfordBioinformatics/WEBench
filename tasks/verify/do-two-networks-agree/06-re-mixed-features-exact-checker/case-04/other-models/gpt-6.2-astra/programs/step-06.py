# WHY: Characterize the global affine constraints for the second- and third-layer ReLUs, without evaluating at inputs.
import numpy as np,pickle
from collections import Counter
rep,itr,diff=pickle.load(open('/work/analysis.pkl','rb')); C=np.load('/work/cert.npz')
def groups(n,l): return set(C[f'{n}_group'][l-1,C[f'{n}_kind'][l-1]==2].astype(int))
def describe(gs,l,mx):
    print('size',len(gs))
    sig=Counter()
    for i,g in enumerate(sorted(gs)):
        v=rep[(l,g)]
        c=v.get((-1,0),0); cs=[a for k,a in v.items() if k[0]>=0]; vs=np.array(cs)
        sign='nonneg' if min(cs)>=0 else ('nonpos' if max(cs)<=0 else 'mixed')
        sig[(sign,tuple(sorted(set(k[0] for k in v if k[0]>=0))))]+=1
        if i<mx:
            print(g, 'const',c,'len',len(cs),'sign',sign,'pos',sum(vs>0),'min med max',min(cs),np.median(vs),max(cs),'const/sumabs',round(c/sum(abs(vs)),3))
    print('types',sig)
for l in (2,3):
    ga,gb=groups('a',l),groups('b',l)
    print(l,'shared')
    describe(ga&gb,l,14)
    print(l,'unshared A')
    describe(ga-gb,l,30)
