# WHY: Weight-only analysis of the certificate attempt (allowed): examine the interval bounds
# (LB, u) of layer-2 group expressions, split by shared vs A-only vs B-only, and the exact
# difference vectors between A-only and B-only groups. If the unshared (perturbed) units are
# active only in a tiny region (u << |LB|), the instance is likely case D with a small
# difference set; if they are generically active, the perturbations must cancel (case E).
import numpy as np, pickle
from fractions import Fraction as F
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; scales=d['scales']; guint=d['guint']
NX=16
def code(l,k): return NX+l*512+k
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
    shared=set(GA)&set(GB); onlyA=set(GA)-GB; onlyB=set(GB)-GA
    print('=== layer',l+1,'shared',len(shared),'A-only',len(onlyA),'B-only',len(onlyB))
    stats={}
    for name,S in (('shared',shared),('Aonly',onlyA),('Bonly',onlyB),):
        us=[]; lbs=[]
        for g in S:
            e=GA[g] if g in GA else GB[g]
            lo,hi=bounds(e)
            us.append(float(hi)); lbs.append(float(lo))
        us=np.array(us); lbs=np.array(lbs)
        print(' ',name,'u: median',np.median(us),'max',us.max(),'frac u<1:',float(np.mean(us<1)),'frac u<0.01:',float(np.mean(us<0.01)))
        print(' ',name,'LB: median',np.median(lbs),'min',lbs.min(),'frac LB<-1000:',float(np.mean(lbs<-1000)))
