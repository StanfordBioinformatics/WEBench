# WHY: Weight-only analysis of the certificate attempt (allowed): examine interval bounds of
# layer-2/3 group expressions, split by shared vs A-only vs B-only, to judge whether the
# unshared (perturbed) units are generically active (then differences must cancel, case E) or
# confined to a tiny region (then likely case D).
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; guint=d['guint']
NX=16
def bounds(e):
    lo=F(0); hi=F(0)
    for var,c in e.items():
        if var=='const': lo+=c; hi+=c
        elif isinstance(var,int) and var<NX: lo+=min(-c,c); hi+=max(-c,c)
        else:
            u=guint[var]; lo+=min(F(0),c*u); hi+=max(F(0),c*u)
    return lo,hi
def collect(net,l):
    out={}
    for i in range(256):
        if kinds[net][l][i]==2:
            g=groups[net][l][i]
            if g not in out: out[g]=exprs[net][l][i]
    return out
for l in (1,2):
    GA=collect('A',l); GB=collect('B',l)
    shared=set(GA)&set(GB); onlyA=set(GA)-set(GB); onlyB=set(GB)-set(GA)
    print('=== layer',l+1,'shared',len(shared),'A-only',len(onlyA),'B-only',len(onlyB))
    for name,S in (('shared',shared),('Aonly',onlyA),('Bonly',onlyB)):
        us=[]; lbs=[]
        for g in S:
            e=GA[g] if g in GA else GB[g]
            lo,hi=bounds(e)
            us.append(float(hi)); lbs.append(float(lo))
        us=np.array(us); lbs=np.array(lbs)
        print(' ',name,'n',len(us),'u: median',np.median(us),'max',us.max(),'frac u<1:',float(np.mean(us<1)),'frac u<0.01:',float(np.mean(us<0.01)))
        print('   LB: median',np.median(lbs),'min',lbs.min(),'frac LB<-1000:',float(np.mean(lbs<-1000)))
