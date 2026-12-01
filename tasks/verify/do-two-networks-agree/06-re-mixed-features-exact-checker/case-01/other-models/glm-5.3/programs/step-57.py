# WHY: Reconstruct the classification and compute the mismatched output terms with their interval bounds, to identify where the difference lives. (Syntax fix.)
import numpy as np
from math import gcd
from fractions import Fraction as F

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}

def sig(vec):
    d = 1
    for f in vec: d = d*f.denominator//gcd(d, f.denominator)
    ints = [int(f*d) for f in vec]
    g = 0
    for v in ints: g = gcd(g, abs(v))
    if g == 0: return tuple([0]*len(vec))
    return tuple(v//g for v in ints)

def split2(f):
    n = f.numerator; dd = f.denominator; p = 0
    while n % 2 == 0: n//=2; p+=1
    while dd % 2 == 0: dd//=2; p-=1
    return F(n, dd), p

xkeys=[('x',i) for i in range(16)]

def unit_bounds(d,c,varkeys,ubounds):
    ub=c; lb=c
    for k in varkeys:
        coef=d.get(k,F(0))
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        if coef>0: ub+=coef*hi; lb+=coef*lo
        else: ub+=coef*lo; lb+=coef*hi
    return lb,ub

def classify(exprs, varkeys, ubounds):
    kinds={}; gassign={}; scales={}; gdefs={}; rest=[]
    bounds={}
    for u in exprs:
        d,c=exprs[u]
        lb,ub=unit_bounds(d,c,varkeys,ubounds)
        bounds[u]=(lb,ub)
        if ub<=0: kinds[u]=0
        elif lb>=0: kinds[u]=1
        else: rest.append(u)
    sigs={}
    for u in rest:
        d,c=exprs[u]
        vec=[d.get(k,F(0)) for k in varkeys]+[c]
        sigs.setdefault(sig(vec),[]).append(u)
    gcount=0
    for s,members in sigs.items():
        first=next(i for i,v in enumerate(s) if v!=0)
        cs={}
        for u in members:
            d,c=exprs[u]
            vec=[d.get(k,F(0)) for k in varkeys]+[c]
            cs[u]=vec[first]/F(s[first])
        ps={}; B=1
        for u in members:
            a,p=split2(cs[u]); ps[u]=(a,p)
            B=B*a.denominator//gcd(B,a.denominator)
        oddints={u:ps[u][0].numerator*(B//ps[u][0].denominator) for u in members}
        g=0
        for v in oddints.values(): g=gcd(g,v)
        oddints={u:v//g for u,v in oddints.items()}
        pmin=min(p for _,p in ps.values()); pmax=max(p for _,p in ps.values())
        t=-(pmin+pmax)//2
        t=min(t,29-pmax); t=max(t,-30-pmin)
        grp=gcount; gcount+=1
        u0=members[0]
        s0=F(B//g)*F(2)**t
        gdefs[grp]=[F(v)*cs[u0]/s0 for v in s]
        for u in members:
            kinds[u]=2; gassign[u]=grp
            a,p=ps[u]
            scales[u]=F(oddints[u])*F(2)**(p+t)
    return kinds,gassign,scales,gdefs,gcount,bounds

def bounds_of(vec,varkeys,ubounds):
    ub=vec[-1]
    for i,k in enumerate(varkeys):
        coef=vec[i]
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        ub+=max(coef*lo,coef*hi)
    return max(F(0),ub)

exprs1={}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d={('x',j):F(float(W1[i,j])) for j in range(16) if W1[i,j]!=0}
        exprs1[(N,i)]=(d,F(float(b1[i])))
kinds1,gassign1,scales1,gdefs1,ng1,bnds1=classify(exprs1,xkeys,None)
ub1={g:bounds_of(v,xkeys,{k:F(1) for k in xkeys}) for g,v in gdefs1.items()}
varkeys2=xkeys+[('g',1,g) for g in range(ng1)]
ubounds2={('x',i):F(1) for i in range(16)}; ubounds2.update({('g',1,g):ub1[g] for g in range(ng1)})

def build_layer(N,l,pk,pga,psc,prev_exprs,varkeys):
    Wm=net[N][f'W{l}']; bm=net[N][f'b{l}']
    exprs={}
    for i in range(Wm.shape[0]):
        acc={}; const=F(float(bm[i]))
        for j in range(Wm.shape[1]):
            w=F(float(Wm[i,j]))
            if w==0: continue
            kd=pk[(N,j)]
            if kd==0: continue
            if kd==1:
                d,c=prev_exprs[(N,j)]
                for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
                const+=w*c
            else:
                key=('g',l-1,pga[(N,j)])
                acc[key]=acc.get(key,F(0))+w*psc[(N,j)]
        exprs[(N,i)]=(acc,const)
    return exprs

exprs2=build_layer('A',2,kinds1,gassign1,scales1,exprs1,varkeys2)
exprs2.update(build_layer('B',2,kinds1,gassign1,scales1,exprs1,varkeys2))
kinds2,gassign2,scales2,gdefs2,ng2,bnds2=classify(exprs2,varkeys2,ubounds2)
ub2={g:bounds_of(v,varkeys2,ubounds2) for g,v in gdefs2.items()}
varkeys3=xkeys+[('g',1,g) for g in range(ng1)]+[('g',2,g) for g in range(ng2)]
ubounds3=dict(ubounds2); ubounds3.update({('g',2,g):ub2[g] for g in range(ng2)})
exprs3=build_layer('A',3,kinds2,gassign2,scales2,exprs2,varkeys3)
exprs3.update(build_layer('B',3,kinds2,gassign2,scales2,exprs2,varkeys3))
kinds3,gassign3,scales3,gdefs3,ng3,bnds3=classify(exprs3,varkeys3,ubounds3)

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
keys=set(yA[0])|set(yB[0])
mis=[]
for k in sorted(keys,key=str):
    a=yA[0].get(k,F(0)); b=yB[0].get(k,F(0))
    if a!=b: mis.append((k,a,b))
print('constant diff:', float(yA[1]-yB[1]))
print('num mismatched terms:', len(mis))
from collections import Counter
print('by layer:', dict(Counter(k[1] for k,a,b in mis)))

# group bounds for mismatched groups
def group_bounds(gdefs, bnds, gassign, kinds):
    out={}
    for u,kd in kinds.items():
        if kd==2:
            g=gassign[u]
            lb,ub=bnds[u]
            if g not in out: out[g]=[lb,ub,[u]]
            else:
                out[g][0]=min(out[g][0],lb); out[g][1]=max(out[g][1],ub); out[g][2].append(u)
    return out
gb2=group_bounds(gdefs2,bnds2,gassign2,kinds2)
gb3=group_bounds(gdefs3,bnds3,gassign3,kinds3)

narrow=[]; wide=[]
for k,a,b in mis:
    l=k[1]; g=k[2]
    if l==2: info=gb2.get(g)
    else: info=gb3.get(g)
    if info is None: continue
    lb,ub,mem=info
    coef=float(a-b)
    if (ub<=50) or (lb>=-50): narrow.append((k,coef,lb,ub,mem))
    else: wide.append((k,coef,lb,ub,mem))
print('narrow groups:',len(narrow),'wide groups:',len(wide))
print('\n--- narrow mismatched groups sorted by |coef| ---')
for k,coef,lb,ub,mem in sorted(narrow,key=lambda t:-abs(t[1]))[:40]:
    print(f"{k}: coef={coef:.6g} lb={float(lb):.6g} ub={float(ub):.6g} members={mem}")
print('\n--- wide mismatched groups top 25 ---')
for k,coef,lb,ub,mem in sorted(wide,key=lambda t:-abs(t[1]))[:25]:
    print(f"{k}: coef={coef:.6g} lb={float(lb):.6g} ub={float(ub):.6g} members={mem[:3]}")
