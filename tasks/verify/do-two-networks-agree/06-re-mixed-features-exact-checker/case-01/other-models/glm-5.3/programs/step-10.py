# WHY: The EXECUTE check shows A and B agree at 8 points (differences ~1e-11, rounding only), so case E likely holds. My certificate failed because units that are always-active (kind 1 candidates) were forced into kind-2 singleton groups, destroying affine propagation. Redo classification: first try kind 0 (upper bound ≤ 0) and kind 1 (lower bound ≥ 0) by interval bounds; only then kind-2 proportional groups for the remaining units.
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
    return tuple(v//g for v in ints)

def split2(f):
    n = f.numerator; dd = f.denominator; p = 0
    while n % 2 == 0: n//=2; p+=1
    while dd % 2 == 0: dd//=2; p-=1
    return F(n, dd), p

net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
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

def classify(exprs, varkeys, ubounds, verbose=True):
    kinds={}; gassign={}; scales={}; gdefs={}
    rest=[]
    for u in exprs:
        d,c=exprs[u]
        lb,ub=unit_bounds(d,c,varkeys,ubounds)
        if ub<=0: kinds[u]=0
        elif lb>=0: kinds[u]=1
        else: rest.append(u)
    sigs={}
    for u in rest:
        d,c=exprs[u]
        vec=[d.get(k,F(0)) for k in varkeys]+[c]
        sigs.setdefault(sig(vec),[]).append(u)
    gcount=0; problems=[]
    for s,members in sigs.items():
        first=next((i for i,v in enumerate(s) if v!=0),None)
        cs={}; ok=True
        for u in members:
            d,c=exprs[u]
            vec=[d.get(k,F(0)) for k in varkeys]+[c]
            cu=vec[first]/F(s[first])
            if cu<=0: ok=False; break
            cs[u]=cu
        if not ok:
            problems.append(('sign',members)); continue
        ps={}; B=1
        for u in members:
            a,p=split2(cs[u]); ps[u]=(a,p)
            B=B*a.denominator//gcd(B,a.denominator)
        oddints={u:ps[u][0].numerator*(B//ps[u][0].denominator) for u in members}
        g=0
        for v in oddints.values(): g=gcd(g,v)
        if g==0: g=1
        oddints={u:v//g for u,v in oddints.items()}
        if max(oddints.values())>=2**53:
            problems.append(('bigodd',members)); continue
        pmin=min(p for _,p in ps.values()); pmax=max(p for _,p in ps.values())
        t=-(pmin+pmax)//2
        t=min(t,29-pmax); t=max(t,-30-pmin)
        if not(pmin+t>=-30 and pmax+t<=29):
            problems.append(('range',members)); continue
        grp=gcount; gcount+=1
        u0=members[0]; c0=cs[u0]
        s0=F(B//g)*F(2)**t
        gdefs[grp]=[F(v)*c0/s0 for v in s]
        for u in members:
            kinds[u]=2; gassign[u]=grp
            a,p=ps[u]
            scales[u]=F(oddints[u])*F(2)**(p+t)
    if verbose:
        cnt={0:0,1:0,2:0}
        for v in kinds.values(): cnt[v]=cnt.get(v,0)+1
        print('  kinds:',cnt,'groups:',gcount,'problems:',problems[:5])
    return kinds,gassign,scales,gdefs,gcount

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
print('layer1')
kinds1,gassign1,scales1,gdefs1,ng1=classify(exprs1,xkeys,None)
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
print('layer2')
kinds2,gassign2,scales2,gdefs2,ng2=classify(exprs2,varkeys2,ubounds2)
ub2={g:bounds_of(v,varkeys2,ubounds2) for g,v in gdefs2.items()}
varkeys3=xkeys+[('g',1,g) for g in range(ng1)]+[('g',2,g) for g in range(ng2)]
ubounds3=dict(ubounds2); ubounds3.update({('g',2,g):ub2[g] for g in range(ng2)})
exprs3=build_layer('A',3,kinds2,gassign2,scales2,exprs2,varkeys3)
exprs3.update(build_layer('B',3,kinds2,gassign2,scales2,exprs2,varkeys3))
print('layer3')
kinds3,gassign3,scales3,gdefs3,ng3=classify(exprs3,varkeys3,ubounds3)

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
print('OUTPUTS IDENTICAL:',same,'constA',float(yA[1]),'constB',float(yB[1]))
if not same:
    diffs=[(k,yA[0].get(k,F(0)),yB[0].get(k,F(0))) for k in set(yA[0])|set(yB[0]) if yA[0].get(k,F(0))!=yB[0].get(k,F(0))]
    print('num diff terms',len(diffs))
    for k,a,b in diffs[:20]: print('diff',k,float(a),float(b))
import pickle
pickle.dump(dict(kinds1=kinds1,gassign1=gassign1,scales1=scales1,ng1=ng1,
                 kinds2=kinds2,gassign2=gassign2,scales2=scales2,ng2=ng2,
                 kinds3=kinds3,gassign3=gassign3,scales3=scales3,ng3=ng3),open('/work/cert.pkl','wb'))
print('saved')
