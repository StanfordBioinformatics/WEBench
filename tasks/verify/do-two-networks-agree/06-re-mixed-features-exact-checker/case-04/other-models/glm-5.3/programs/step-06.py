# WHY: Weight-only exact algebra (allowed): build the certificate mechanically with Fractions.
# Scheme: every hidden unit is kind 0 if its interval-arithmetic upper bound <=0, else kind 2
# with a group = equivalence class of its pre-activation expression normalized by its first
# nonzero coefficient (scale = |that coefficient| > 0). Groups are shared across A and B.
# Then compare the final output expressions exactly; if identical we have a case-E certificate.
import numpy as np
from fractions import Fraction as F

z=np.load('/work/_public.npz')
def fr(v): return F(float(v))

NX=16
def expr_bounds(e, guint):
    lo=F(0); hi=F(0)
    for var,c in e.items():
        if var<NX:
            lo+=min(c*F(-1),c*F(1)); hi+=max(c*F(-1),c*F(1))
        else:
            u=guint[var]
            lo+=min(F(0),c*u); hi+=max(F(0),c*u)
    return lo,hi

def norm_and_scale(e, order):
    # order: list of var keys ending with 'const'
    vals={k:e.get(k,F(0)) for k in order[:-1]}
    vals['const']=e.get('const',F(0))
    for k in order:
        c=vals[k]
        if c!=0:
            s=abs(c)
            ne={kk:(vv/s) for kk,vv in vals.items() if vv!=0}
            return s, tuple(sorted(((kk,vv) for kk,vv in ne.items()), key=lambda t: str(t[0])))
    return None,None

def process(net):
    W1,b1=[np.array(z[f'{net}_W{l}']) for l in (1,)], None
    Ws=[np.array(z[f'{net}_W{l}']) for l in (1,2,3)]
    bs=[np.array(z[f'{net}_b{l}']) for l in (1,2,3)]
    W4=np.array(z[f'{net}_W4']); b4=fr(np.array(z[f'{net}_b4'])[0])
    kinds=[[],[],[]]; groups=[[],[],[]]; scales=[[],[],[]]
    guint={}  # var code -> u bound
    prev_repr=None  # list of (kind, scale, group) for previous layer
    allgroups=[{}, {}, {}]  # per layer: normalized tuple -> group id  (shared across nets, filled later)
    return Ws,bs,W4,b4,kinds,groups,scales

# We need shared group tables across networks, so do two passes: first pass computes per-net
# per-layer normalized keys, then assign group ids jointly. Simpler: process layer by layer,
# both nets together.
Ws={}; Bs={}; W4={}; b4={}
for net in ('A','B'):
    Ws[net]=[np.array(z[f'{net}_W{l}']) for l in (1,2,3)]
    Bs[net]=[np.array(z[f'{net}_b{l}']) for l in (1,2,3)]
    W4[net]=np.array(z[f'{net}_W4'])
    b4[net]=fr(np.array(z[f'{net}_b4'])[0])

kinds={'A':[[],[],[]],'B':[[],[],[]]
groups={'A':[[],[],[]],'B':[[],[],[]]}
scales={'A':[[],[],[]],'B':[[],[],[]}
group_ids={}  # (l, normkey) -> id
guint={}     # var code -> u
code_base=lambda l,k: NX + l*512 + k

for l in range(3):
    # build expressions for both nets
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
                    kd=kinds[net][l-1][j]; sc=scales[net][l-1][j]; gr=groups[net][l-1][j]
                    if kd==0: continue
                    var=code_base(l-1,gr)
                    e[var]=e.get(var,F(0))+w*sc
            exprs[(net,i)]=e
    # classify
    order=list(range(NX))+['const']
    for net in ('A','B'):
        for i in range(256):
            e=exprs[(net,i)]
            if len(e)==1 and e.get('const',F(0))==0:
                # zero expression: bound is 0 <= 0 -> kind 0
                hi=F(0)
            else:
                lo,hi=expr_bounds(e,guint)
            if hi<=0:
                kinds[net][l].append(0); groups[net][l].append(0); scales[net][l].append(F(1))
                continue
            s,key=norm_and_scale(e,order)
            gid=group_ids.get((l,key))
            if gid is None:
                gid=len([1 for (ll,kk),v in group_ids.items() if ll==l])
                group_ids[(l,key)]=gid
            kinds[net][l].append(2); groups[net][l].append(gid); scales[net][l].append(s)
            if s<=0 or s<F(10)**-12 or s>F(10)**12:
                print('BAD SCALE',net,l,i,s)
    # compute u for groups of this layer (need e = expr/scale for first unit of group)
    # find first unit per group
    first={}
    for net in ('A','B'):
        for i in range(256):
            if kinds[net][l][i]==2:
                g=groups[net][l][i]
                if g not in first: first[g]=(net,i)
    for g,(net,i) in first.items():
        e=exprs[(net,i)]; s=scales[net][l][i]
        ee={k:(v/s) for k,v in e.items()}
        lo,hi=expr_bounds(ee,guint)
        guint[code_base(l,g)]=max(F(0),hi)
    print('layer',l+1,'groups used:',len([1 for (ll,k) in group_ids if ll==l]),
          'A kind0:',kinds['A'][l].count(0),'B kind0:',kinds['B'][l].count(0))

# output expressions
outs={}
for net in ('A','B'):
    e={'const':b4[net]}
    for j in range(256):
        w=fr(W4[net][0,j])
        if w==0: continue
        kd=kinds[net][2][j]
        if kd==0: continue
        var=code_base(2,groups[net][2][j])
        e[var]=e.get(var,F(0))+w*scales[net][2][j]
    outs[net]=e
ka=set(outs['A'].items()); kb=set(outs['B'].items())
print('A out vars',len(outs['A']),'B out vars',len(outs['B']))
diff=[k for k in set(list(outs['A'])+list(outs['B'])) if outs['A'].get(k,F(0))!=outs['B'].get(k,F(0))]
print('num differing vars in output:',len(diff))
for k in diff[:20]:
    print(k, outs['A'].get(k,F(0)), outs['B'].get(k,F(0)))
import pickle
pickle.dump({'kinds':kinds,'groups':groups,'scales':scales,'group_ids':group_ids,'guint':guint,'diff':diff},open('/work/cert.pkl','wb'))
