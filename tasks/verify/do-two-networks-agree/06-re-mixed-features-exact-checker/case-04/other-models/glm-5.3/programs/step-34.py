# WHY: Weight-only exact algebra (allowed): rebuild the certificate with the clean "all non-dead
# units are kind 2" scheme (kind 1 is never needed for cross-network sharing), using a correct
# canonical normalization (scan x-codes, then g-codes, then const; previously the scan order
# missed g-variables). Groups are positive-proportionality classes shared across A and B.
# If the final output expressions coincide exactly, this is a valid case-E certificate.
import numpy as np
from fractions import Fraction as F
import pickle

z=np.load('/work/_public.npz')
def fr(v): return F(float(v))
NX=16
def code_base(l,k): return NX + l*512 + k

Ws={};Bs={};W4={};b4={}
for net in ('A','B'):
    Ws[net]=[np.array(z[f'{net}_W{l}']) for l in (1,2,3)]
    Bs[net]=[np.array(z[f'{net}_b{l}']) for l in (1,2,3)]
    W4[net]=np.array(z[f'{net}_W4'])
    b4[net]=fr(np.array(z[f'{net}_b4'])[0])

kinds={'A':[[],[],[]],'B':[[],[],[]]}
groups={'A':[[],[],[]],'B':[[],[],[]]}
scales={'A':[[],[],[]],'B':[[],[],[]]}
group_ids={}
guint={}

def sortkey(k):
    if k=='const': return (1,0)
    return (0,k)

def expr_bounds(e):
    lo=F(0); hi=F(0)
    for var,c in e.items():
        if var=='const': lo+=c; hi+=c
        elif var<NX: lo+=min(-c,c); hi+=max(-c,c)
        else:
            u=guint[var]; lo+=min(F(0),c*u); hi+=max(F(0),c*u)
    return lo,hi

all_expr={'A':[[],[],[]],'B':[[],[],[]]}
for l in range(3):
    exprs={}
    for net in ('A','B'):
        W=Ws[net][l]; b=Bs[net][l]
        for i in range(256):
            e={'const':fr(b[i])}
            if l==0:
                for j in range(NX):
                    w=fr(W[i,j])
                    if w!=0: e[j]=e.get(j,F(0))+w
            else:
                for j in range(256):
                    w=fr(W[i,j])
                    if w==0: continue
                    if kinds[net][l-1][j]==0: continue
                    var=code_base(l-1,groups[net][l-1][j])
                    e[var]=e.get(var,F(0))+w*scales[net][l-1][j]
            exprs[(net,i)]=e
    for net in ('A','B'):
        for i in range(256):
            e=exprs[(net,i)]
            all_expr[net][l].append(e)
            lo,hi=expr_bounds(e)
            if hi<=0:
                kinds[net][l].append(0); groups[net][l].append(0); scales[net][l].append(F(1))
                continue
            # first nonzero in canonical order
            s=None
            for k in sorted(e.keys(), key=sortkey):
                if e[k]!=0: s=abs(e[k]); break
            assert s is not None, (net,l,i)
            ne={k:(v/s) for k,v in e.items() if v!=0}
            key=tuple(sorted(((sortkey(kk),) if False else (sortkey(kk),vv) for kk,vv in ne.items())))
            # canonical key: pairs (sortkey, value)
            key=tuple(sorted((( (1,0) if kk=='const' else (0,kk) ), vv) for kk,vv in ne.items()))
            gid=group_ids.get((l,key))
            if gid is None:
                gid=sum(1 for (ll,kk) in group_ids if ll==l)
                group_ids[(l,key)]=gid
            kinds[net][l].append(2); groups[net][l].append(gid); scales[net][l].append(s)
            if not (F(10)**-12 <= s <= F(10)**12):
                print('SCALE OUT OF RANGE',net,l,i,s)
    # u bounds for this layer's groups (first unit in A-then-B, index order)
    first={}
    for net in ('A','B'):
        for i in range(256):
            if kinds[net][l][i]==2:
                g=groups[net][l][i]
                if g not in first: first[g]=(net,i)
    for g,(net,i) in first.items():
        e=exprs[(net,i)]; s=scales[net][l][i]
        ee={k:(v/s) for k,v in e.items()}
        lo,hi=expr_bounds(ee)
        guint[code_base(l,g)]=max(F(0),hi)
    ng=sum(1 for (ll,k) in group_ids if ll==l)
    # shared keys count
    kA=set();kB=set()
    for net in ('A','B'):
        for i in range(256):
            if kinds[net][l][i]==2:
                e=all_expr[net][l][i]; s=scales[net][l][i]
                for (ll,key),g in group_ids.items():
                    if ll==l and g==groups[net][l][i]:
                        (kA if net=='A' else kB).add(g); break
    print('layer',l+1,'groups',ng,'shared',len(kA&kB),'A-only',len(kA-kB),'B-only',len(kB-kA),
          'A dead',kinds['A'][l].count(0),'B dead',kinds['B'][l].count(0))

outs={}
for net in ('A','B'):
    e={'const':b4[net]}
    for j in range(256):
        w=fr(W4[net][0,j])
        if w==0: continue
        if kinds[net][2][j]==0: continue
        var=code_base(2,groups[net][2][j])
        e[var]=e.get(var,F(0))+w*scales[net][2][j]
    outs[net]=e
diff=[k for k in set(list(outs['A'])+list(outs['B'])) if outs['A'].get(k,F(0))!=outs['B'].get(k,F(0))]
print('output: A terms',len(outs['A']),'B terms',len(outs['B']),'differing',len(diff))
print('const A',outs['A'].get('const'),'const B',outs['B'].get('const'))
for k in diff[:15]:
    print(k,outs['A'].get(k,F(0)),outs['B'].get(k,F(0)))
pickle.dump({'kinds':kinds,'groups':groups,'scales':scales,'group_ids':group_ids,'guint':guint,
             'all_expr':{n:[[dict(e) for e in all_expr[n][l]] for l in range(3)] for n in ('A','B')}},
            open('/work/cert3.pkl','wb'))
