# WHY: Rebuild the certificate with correct scale handling: within a signature group, scales must be exactly float64-representable rationals satisfying s_i = c_i * s_0 (c_i the exact proportionality factors). Choose s_0 = B*2^t with B = lcm of odd denominators. Then verify all layers and the final output identity exactly.
import numpy as np
from math import gcd
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}

def sig(vec):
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

def split2(f):
    # f positive Fraction -> (odd part as Fraction, power of 2) with f = odd*2^p
    n = f.numerator; dd = f.denominator; p = 0
    while n % 2 == 0: n//=2; p+=1
    while dd % 2 == 0: dd//=2; p-=1
    return F(n, dd), p

net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

xkeys = [('x',i) for i in range(16)]

def classify(exprs, varkeys, ubounds):
    # ubounds: key -> F for g vars; x vars are in [-1,1]
    kinds={}; gassign={}; scales={}; gdefs={}
    mixed=[]
    sigs={}
    for u in exprs:  # insertion order: A units then B units, index order
        d,c = exprs[u]
        vec=[d.get(k,F(0)) for k in varkeys]+[c]
        sigs.setdefault(sig(vec),[]).append(u)
    gcount=0
    problems=[]
    for s,members in sigs.items():
        if s==tuple([0]*(len(varkeys)+1)):
            for u in members:
                d,c=exprs[u]
                if c<=0: kinds[u]=0
                else: kinds[u]=1
            continue
        first=next(i for i,v in enumerate(s) if v!=0)
        cs={}
        ok=True
        for u in members:
            d,c=exprs[u]
            vec=[d.get(k,F(0)) for k in varkeys]+[c]
            cu=vec[first]/F(s[first])
            if cu<=0: ok=False;break
            cs[u]=cu
        if not ok:
            problems.append(('sign',members)); mixed+=members; continue
        # c_i = a_i/b_i * 2^p_i ; need s_i = c_i*s_0 float64-exact
        # choose s_0 = B*2^t, B = lcm of b_i
        B=F(1); ps={}; 
        for u,cu in cs.items():
            a,p=split2(cu); ps[u]=(a,p)
            B = B.lcm(a.denominator) if B.denominator!=1 or True else B
            # lcm of denominators
        B=F(1)
        for u,(a,p) in ps.items():
            den=a.denominator
            B = B*den//gcd(B,den)
        # odd parts of s_i: a_i*(B/den_i) -> integer odd; check < 2^53
        mx=1
        for u,(a,p) in ps.items():
            oddint = a.numerator*(B//a.denominator)
            mx=max(mx,oddint)
        if mx >= 2**53:
            problems.append(('bigodd',members,mx)); mixed+=members; continue
        # choose t so all s_i in [1e-9,1e9] (safe margin inside [1e-12,1e12])
        # s_i = a_i*(B/den_i) * 2^(p_i+t)
        pmin=min(p for _,p in ps.values()); pmax=max(p for _,p in ps.values())
        t = -((pmin+pmax)//2)
        # s_i exponent range: p_i+t in [pmin+t, pmax+t]; want 2^(pmax+t)*mx <= 1e9 -> pmax+t <= 29
        # want 2^(pmin+t) >= 1e-9 -> pmin+t >= -30
        t = min(t, 29-pmax); t = max(t, -30-pmin)
        if not (pmin+t>=-30 and pmax+t<=29):
            problems.append(('range',members,pmin,pmax)); mixed+=members; continue
        g=gcount; gcount+=1
        # e = z_0 / s_0 ; z_0 = c_0 * s_sig ; s_0 = B*2^t ; e = c_0/(B*2^t) * s_sig
        u0=members[0]; c0=cs[u0]
        evec=[F(v)*c0/(B*F(2)**t) for v in s]
        gdefs[g]=evec
        for u in members:
            kinds[u]=2; gassign[u]=g
            a,p=ps[u]
            scales[u]=F(a.numerator*(B//a.denominator))*F(2)**(p+t)
    # fallback for mixed
    for u in mixed:
        d,c=exprs[u]
        ub=c; lb=c
        for k in varkeys:
            coef=d.get(k,F(0))
            if k[0]=='x': lo,hi=F(-1),F(1)
            else: lo,hi=F(0),ubounds[k]
            ub+=max(coef*lo,coef*hi); lb+=min(coef*lo,coef*hi)
        if ub<=0: kinds[u]=0
        elif lb>=0: kinds[u]=1
        else: kinds[u]=None  # unclassifiable
    print('  groups:',gcount,'problems:',problems[:5],'unclassifiable:',[u for u,v in kinds.items() if v is None])
    return kinds,gassign,scales,gdefs,gcount

def bounds_of(vec, varkeys, ubounds):
    ub=vec[-1]
    for i,k in enumerate(varkeys):
        coef=vec[i]
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        ub+=max(coef*lo,coef*hi)
    return max(F(0),ub)

# Layer 1
exprs1={}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d={('x',j):F(float(W1[i,j])) for j in range(16)}
        exprs1[(N,i)]=(d,F(float(b1[i])))
print('layer1')
kinds1,gassign1,scales1,gdefs1,ng1=classify(exprs1,xkeys,None)
ub1={g:bounds_of(v,xkeys,{k:F(1) for k in xkeys}) for g,v in gdefs1.items()}
varkeys2=xkeys+[('g',1,g) for g in range(ng1)]
ub2_1={('g',1,g):ub1[g] for g in range(ng1)}

def build_layer(N,l,pkinds,pgassign,pscales,prev_exprs,varkeys):
    Wm=net[N][f'W{l}']; bm=net[N][f'b{l}']
    exprs={}
    for i in range(Wm.shape[0]):
        acc={}; const=F(float(bm[i]))
        for j in range(Wm.shape[1]):
            w=F(float(Wm[i,j]))
            if w==0: continue
            kd=pkinds[(N,j)]
            if kd==0: continue
            if kd==1:
                d,c=prev_exprs[(N,j)]
                for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
                const+=w*c
            else:
                key=('g',l-1,pgassign[(N,j)])
                acc[key]=acc.get(key,F(0))+w*pscales[(N,j)]
        exprs[(N,i)]=(acc,const)
    return exprs

exprs2=build_layer('A',2,kinds1,gassign1,scales1,exprs1,varkeys2)
exprs2.update(build_layer('B',2,kinds1,gassign1,scales1,exprs1,varkeys2))
print('layer2')
kinds2,gassign2,scales2,gdefs2,ng2=classify(exprs2,varkeys2,ub2_1)
ubounds2={('x',i):F(1) for i in range(16)}; ubounds2.update(ub2_1)
ub2={g:bounds_of(v,varkeys2,ubounds2) for g,v in gdefs2.items()}
varkeys3=xkeys+[('g',1,g) for g in range(ng1)]+[('g',2,g) for g in range(ng2)]
ubounds3=dict(ubounds2); ubounds3.update({('g',2,g):ub2[g] for g in range(ng2)})

exprs3=build_layer('A',3,kinds2,gassign2,scales2,exprs2,varkeys3)
exprs3.update(build_layer('B',3,kinds2,gassign2,scales2,exprs2,varkeys3))
print('layer3')
kinds3,gassign3,scales3,gdefs3,ng3=classify(exprs3,varkeys3,ubounds3)
ubounds3b=dict(ubounds3); ubounds3b.update({('g',3,g):bounds_of(v,varkeys3,ubounds3) for g,v in gdefs3.items()})

def out_expr(N):
    W4=net[N]['W4']; b4=net[N]['b4']
    acc={}; const=F(float(b4[0]))
    for j in range(256):
        w=F(float(W4[0,j]))
        if w==0: continue
        kd=kinds3[(N,j)]
        if kd==0: continue
        if kd==1:
            d,c=exprs3[(N,j)]
            for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
            const+=w*c
        else:
            key=('g',3,gassign3[(N,j)])
            acc[key]=acc.get(key,F(0))+w*scales3[(N,j)]
    return acc,const

yA=out_expr('A'); yB=out_expr('B')
same=(yA[1]==yB[1]) and all(yA[0].get(k,F(0))==yB[0].get(k,F(0)) for k in set(yA[0])|set(yB[0]))
print('OUTPUTS IDENTICAL:',same, 'constA',float(yA[1]),'constB',float(yB[1]))
if not same:
    for k in sorted(set(yA[0])|set(yB[0]),key=str):
        a=yA[0].get(k,F(0)); b=yB[0].get(k,F(0))
        if a!=b: print('diff',k,float(a),float(b))
import pickle
pickle.dump(dict(kinds1,gassign1,scales1,ng1,kinds2,gassign2,scales2,ng2,kinds3,gassign3,scales3,ng3),open('/work/cert.pkl','wb'))
print('saved')
