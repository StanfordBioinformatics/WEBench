# WHY: Weight-only exact algebra (allowed), second attempt: classify each hidden unit as
# kind 0 (interval upper bound <= 0), kind 1 (interval lower bound >= 0, so relu is identity
# and the unit's exact affine expression is propagated downstream), else kind 2 (group keyed
# by the normalized pre-activation expression, scale = |first nonzero coefficient|, groups
# shared between A and B). Then compare the output expressions exactly.
import numpy as np
from fractions import Fraction as F
import pickle

z=np.load('/work/_public.npz')
def fr(v): return F(float(v))
NX=16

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
def code_base(l,k): return NX + l*512 + k

def expr_bounds(e):
    lo=F(0); hi=F(0)
    for var,c in e.items():
        if var=='const': lo+=c; hi+=c
        elif var<NX: lo+=min(-c,c); hi+=max(-c,c)
        else:
            u=guint[var]; lo+=min(F(0),c*u); hi+=max(F(0),c*u)
    return lo,hi

ORDER=list(range(NX))+['const']
exprs_all={'A':[[],[],[]],'B':[[],[],[]]}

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
                    kd=kinds[net][l-1][j]
                    if kd==0: continue
                    if kd==1:
                        pe=exprs_all[net][l-1][j]
                        for k2,v2 in pe.items():
                            e[k2]=e.get(k2,F(0))+w*v2
                    else:
                        var=code_base(l-1,groups[net][l-1][j])
                        e[var]=e.get(var,F(0))+w*scales[net][l-1][j]
            exprs[(net,i)]=e
    for net in ('A','B'):
        for i in range(256):
            e=exprs[(net,i)]
            exprs_all[net][l].append(e)
            lo,hi=expr_bounds(e)
            if hi<=0:
                kinds[net][l].append(0); groups[net][l].append(0); scales[net][l].append(F(1)); continue
            if lo>=0:
                kinds[net][l].append(1); groups[net][l].append(0); scales[net][l].append(F(1)); continue
            s=None
            for k in ORDER:
                c=e.get(k,F(0))
                if c!=0: s=abs(c); break
            ne={k:(v/s) for k,v in e.items() if v!=0}
            key=tuple(sorted(((str(kk),vv) for kk,vv in ne.items())))
            gid=group_ids.get((l,key))
            if gid is None:
                gid=sum(1 for (ll,kk) in group_ids if ll==l)
                group_ids[(l,key)]=gid
            kinds[net][l].append(2); groups[net][l].append(gid); scales[net][l].append(s)
    # bounds for group variables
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
    # stats: shared vs exclusive keys
    keysA=set(); keysB=set()
    for net in ('A','B'):
        for i in range(256):
            if kinds[net][l][i]==2:
                e=exprs[(net,i)]; s=scales[net][l][i]
                ne={k:(v/s) for k,v in e.items() if v!=0}
                key=tuple(sorted(((str(kk),vv) for kk,vv in ne.items())))
                (keysA if net=='A' else keysB).add(key)
    print('layer',l+1,'groups',sum(1 for (ll,k) in group_ids if ll==l),
          'A kind0/1/2',kinds['A'][l].count(0),kinds['A'][l].count(1),kinds['A'][l].count(2),
          'B kind0/1/2',kinds['B'][l].count(0),kinds['B'][l].count(1),kinds['B'][l].count(2),
          'shared keys',len(keysA&keysB),'A-only',len(keysA-keysB),'B-only',len(keysB-keysA))

outs={}
for net in ('A','B'):
    e={'const':b4[net]}
    for j in range(256):
        w=fr(W4[net][0,j])
        if w==0: continue
        kd=kinds[net][2][j]
        if kd==0: continue
        if kd==1:
            for k2,v2 in exprs_all[net][2][j].items():
                e[k2]=e.get(k2,F(0))+w*v2
        else:
            var=code_base(2,groups[net][2][j])
            e[var]=e.get(var,F(0))+w*scales[net][2][j]
    outs[net]=e
diff=[k for k in set(list(outs['A'])+list(outs['B'])) if outs['A'].get(k,F(0))!=outs['B'].get(k,F(0))]
print('A out terms',len(outs['A']),'B out terms',len(outs['B']),'differing',len(diff))
for k in diff[:10]:
    print(k,outs['A'].get(k,F(0)),outs['B'].get(k,F(0)))
pickle.dump({'kinds':kinds,'groups':groups,'scales':scales,'group_ids':group_ids,'guint':guint,
             'exprs':{n:[[dict(e) for e in exprs_all[n][l]] for l in range(3)] for n in ('A','B')},
             'diff':diff},open('/work/cert2.pkl','wb'))
