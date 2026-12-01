# WHY: Build the certificate layer by layer in exact rational arithmetic. Layer 1: classify units as dead (kind 0), always-active (kind 1), or matched-across-networks (kind 2, proportional pre-activations). Then propagate to layers 2, 3 and the outputs, checking everything exactly.
import numpy as np
from math import gcd
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}

def sig(vec):
    # vec: list of Fractions. canonical integer form up to positive scaling
    d = 1
    for f in vec: d = d*f.denominator//gcd(d, f.denominator)
    ints = [int(f*d) for f in vec]
    g = 0
    for v in ints: g = gcd(g, abs(v))
    if g == 0: return tuple([0]*len(vec))
    ints = [v//g for v in ints]
    for v in ints:
        if v != 0:
            if v < 0: ints = [-u for u in ints]
            break
    return tuple(ints)

def odd_part(f):
    # f positive Fraction: return (odd_ratio, power) with f = odd_ratio * 2^power... keep exact
    n = f.numerator; dd = f.denominator
    p = 0
    while n % 2 == 0: n//=2; p+=1
    while dd % 2 == 0: dd//=2; p-=1
    return F(n, dd), p  # f = odd_ratio * 2^p, odd_ratio has odd num and den

net = {}
for N in ['A','B']:
    net[N] = dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
                  W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
                  W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
                  W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4']))

L = 16  # x vars
xkeys = [('x',i) for i in range(16)]

def classify_layer(exprs, varkeys, ubounds):
    # exprs: dict unit-> (dict key->F, const F) ; varkeys: ordered list; ubounds: key->F (upper bound of var, vars in [0,u] or [-1,1] for x)
    # returns kinds, groups, scales, canonical e per group, u per group
    sigs = {}
    for u,(d,c) in exprs.items():
        vec = [d.get(k, F(0)) for k in varkeys] + [c]
        sigs.setdefault(sig(vec), []).append(u)
    # find cross-network matches: units tagged with network
    kinds = {}; groups = {}; scales = {}; 
    group_defs = {}  # group -> (evec Fractions over varkeys+const)
    gu = {}          # group -> upper bound of e
    gassign = {}     # unit -> group
    gcount = 0
    mixed = []
    for s, members in sigs.items():
        if s == tuple([0]*(len(varkeys)+1)):
            for u in members:
                d,c = exprs[u]
                if c <= 0: kinds[u]=0
                else: kinds[u]=1
            continue
        # all members share direction; check they are all same network? No - group can span.
        # compute c_u factor: vec_u = c_u * s
        first = next(i for i,v in enumerate(s) if v!=0)
        cs = {}
        ok = True
        for u in members:
            d,c = exprs[u]
            vec = [d.get(k, F(0)) for k in varkeys] + [c]
            cu = vec[first]/s[first]
            if cu <= 0: ok=False; break
            cs[u] = cu
        if not ok:
            for u in members: mixed.append(u)
            continue
        # common odd part
        op = None; ps = {}
        for u,cu in cs.items():
            o,p = odd_part(cu)
            ps[u]=p
            if op is None: op=o
            elif o != op: ok=False; break
        if not ok:
            for u in members: mixed.append(u)
            continue
        # choose t to keep scales in range: s_u = 2^(p_u - t)
        pmin = min(ps.values()); pmax = max(ps.values())
        # want 2^(p-t) in [1e-9,1e9] for all: t in [p-30, p+30] approx (2^30~1e9)
        t = (pmin+pmax)//2
        t = max(min(t, pmax+29), pmin-29)
        g = gcount; gcount += 1
        evec = [F(sv) * op * (F(2)**(t)) for sv in s]  # e = op * 2^t * s  (over varkeys + const at end)
        group_defs[g] = evec
        for u in members:
            kinds[u]=2; gassign[u]=g
            scales[u] = F(2)**(ps[u]-t)
    # unmatched/mixed: try kind 0/1 by interval bounds
    for u in mixed:
        d,c = exprs[u]
        ub = c; lb = c
        for k in varkeys:
            coef = d.get(k, F(0))
            if k[0]=='x': lo,hi = F(-1),F(1)
            else: lo,hi = F(0),ubounds[k]
            ub += max(coef*lo, coef*hi)
            lb += min(coef*lo, coef*hi)
        if ub <= 0: kinds[u]=0
        elif lb >= 0: kinds[u]=1
        else: raise Exception(f"unit {u} unclassifiable: lb={float(lb)} ub={float(ub)}")
    return kinds, gassign, scales, group_defs, gcount

# ---------------- Layer 1 ----------------
exprs1 = {}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d = {('x',j): F(float(W1[i,j])) for j in range(16) if W1[i,j]!=0}
        exprs1[(N,i)] = (d, F(float(b1[i])))
kinds1, gassign1, scales1, gdefs1, ng1 = classify_layer(exprs1, xkeys, {k:F(1) for k in xkeys})
print('layer1: groups', ng1, 'kinds counts', {0:sum(1 for v in kinds1.values() if v==0),1:sum(1 for v in kinds1.values() if v==1),2:sum(1 for v in kinds1.values() if v==2)})
# compute u[1,k]
ub1 = {}
for g,ev in gdefs1.items():
    ub = ev[-1]
    for i,kk in enumerate(xkeys):
        coef = ev[i]
        ub += max(coef*F(-1), coef*F(1))
    ub1[g] = max(F(0), ub)
gkeys1 = [('g',1,g) for g in range(ng1)]
varkeys2 = xkeys + gkeys1
ubounds2 = {('x',i):None for i in range(16)}
ubounds2.update({('g',1,g): ub1[g] for g in range(ng1)})
# bounds dict: for x we handle separately; pass interval info instead
# modify: classify uses ubounds only for non-x vars; ok since x handled by k[0]=='x'

def build_layer(N, l, prev_kinds, prev_gassign, prev_scales, varkeys):
    # returns exprs for layer l units of network N
    Wm = net[N][f'W{l}']; bm = net[N][f'b{l}']
    exprs = {}
    n = Wm.shape[0]
    for i in range(n):
        acc = {}
        const = F(float(bm[i]))
        for j in range(Wm.shape[1]):
            w = F(float(Wm[i,j]))
            if w == 0: continue
            kd = prev_kinds[(N,j)]
            if kd == 0: continue
            elif kd == 1:
                # contribution: pre-activation expr of unit j - need stored; pass exprs of prev layer
                d,c = prev_exprs[(N,j)]
                for k,co in d.items(): acc[k] = acc.get(k,F(0)) + w*co
                const += w*c
            else:
                key = ('g', l-1, prev_gassign[(N,j)])
                acc[key] = acc.get(key,F(0)) + w*prev_scales[(N,j)]
        exprs[(N,i)] = (acc, const)
    return exprs

prev_exprs = exprs1
exprs2 = {}
for N in ['A','B']:
    e = build_layer(N, 2, kinds1, gassign1, scales1, varkeys2)
    exprs2.update(e)
kinds2, gassign2, scales2, gdefs2, ng2 = classify_layer(exprs2, varkeys2, ubounds2)
print('layer2: groups', ng2, 'kinds counts', {0:sum(1 for v in kinds2.values() if v==0),1:sum(1 for v in kinds2.values() if v==1),2:sum(1 for v in kinds2.values() if v==2)})
ub2 = {}
for g,ev in gdefs2.items():
    ub = ev[-1]
    for i,kk in enumerate(varkeys2):
        coef = ev[i]
        if kk[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds2[kk]
        ub += max(coef*lo, coef*hi)
    ub2[g] = max(F(0), ub)
gkeys2 = [('g',2,g) for g in range(ng2)]
varkeys3 = xkeys + gkeys1 + gkeys2
ubounds3 = dict(ubounds2); ubounds3.update({('g',2,g): ub2[g] for g in range(ng2)})
prev_exprs = exprs2
exprs3 = {}
for N in ['A','B']:
    e = build_layer(N, 3, kinds2, gassign2, scales2, varkeys3)
    exprs3.update(e)
kinds3, gassign3, scales3, gdefs3, ng3 = classify_layer(exprs3, varkeys3, ubounds3)
print('layer3: groups', ng3, 'kinds counts', {0:sum(1 for v in kinds3.values() if v==0),1:sum(1 for v in kinds3.values() if v==1),2:sum(1 for v in kinds3.values() if v==2)})
ub3 = {}
for g,ev in gdefs3.items():
    ub = ev[-1]
    for i,kk in enumerate(varkeys3):
        coef = ev[i]
        if kk[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds3[kk]
        ub += max(coef*lo, coef*hi)
    ub3[g] = max(F(0), ub)

# outputs
def out_expr(N):
    W4=net[N]['W4']; b4=net[N]['b4']
    acc = {}; const = F(float(b4[0]))
    for j in range(256):
        w = F(float(W4[0,j]))
        if w==0: continue
        kd = kinds3[(N,j)]
        if kd==0: continue
        elif kd==1:
            d,c = exprs3[(N,j)]
            for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
            const += w*c
        else:
            key=('g',3,gassign3[(N,j)])
            acc[key]=acc.get(key,F(0))+w*scales3[(N,j)]
    return acc, const

yA = out_expr('A'); yB = out_expr('B')
print('output A terms', len(yA[0]), 'B terms', len(yB[0]))
print('const A', float(yA[1]), 'B', float(yB[1]))
diffkeys = set(yA[0])|set(yB[0])
same = (yA[1]==yB[1]) and all(yA[0].get(k,F(0))==yB[0].get(k,F(0)) for k in diffkeys)
print('OUTPUTS IDENTICAL:', same)
if not same:
    for k in sorted(diffkeys, key=str):
        a=yA[0].get(k,F(0)); b=yB[0].get(k,F(0))
        if a!=b: print('diff at',k,'A',float(a),'B',float(b))
np.save('/work/state.npy', np.array([0]))
import pickle
with open('/work/cert.pkl','wb') as f:
    pickle.dump(dict(kinds1=kinds1,gassign1=gassign1,scales1=scales1,gdefs1=gdefs1,ng1=ng1,
                    kinds2=kinds2,gassign2=gassign2,scales2=scales2,gdefs2=gdefs2,ng2=ng2,
                    kinds3=kinds3,gassign3=gassign3,scales3=scales3,gdefs3=gdefs3,ng3=ng3), f)
print('saved')
