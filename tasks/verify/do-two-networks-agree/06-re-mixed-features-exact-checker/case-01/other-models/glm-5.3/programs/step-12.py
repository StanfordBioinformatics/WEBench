# WHY: Index-aligned rescaling is not the mechanism. Go back to the signature-based classification, which succeeded at layer 1 with 180 cross-network groups and no problems, and investigate the layer-2 units in detail: how many A layer-2 units have no B counterpart (singleton groups), and what the cross-network group sizes are.
import pickle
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

def unit_bounds(d,c,varkeys,ubounds):
    ub=c; lb=c
    for k in varkeys:
        coef=d.get(k,F(0))
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        if coef>0: ub+=coef*hi; lb+=coef*lo
        else: ub+=coef*lo; lb+=coef*hi
    return lb,ub

xkeys=[('x',i) for i in range(16)]
# layer 1
exprs1={}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d={('x',j):F(float(W1[i,j])) for j in range(16) if W1[i,j]!=0}
        exprs1[(N,i)]=(d,F(float(b1[i])))

def classify(exprs,varkeys,ubounds,verbose=True):
    kinds={}; gassign={}; scales={}; gdefs={}; rest=[]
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
    gcount=0
    cross=0; singleA=0; singleB=0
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
        na=sum(1 for u in members if u[0]=='A'); nb=len(members)-na
        if na>0 and nb>0: cross+=1
        for u in members:
            kinds[u]=2; gassign[u]=grp
            a,p=ps[u]
            scales[u]=F(oddints[u])*F(2)**(p+t)
    if verbose:
        cnt={0:0,1:0,2:0}
        for v in kinds.values(): cnt[v]=cnt.get(v,0)+1
        sizes={}
        for s,m in sigs.items(): sizes[len(m)]=sizes.get(len(m),0)+1
        print('  kinds:',cnt,'groups:',gcount,'sig sizes:',sizes)
    return kinds,gassign,scales,gdefs,gcount,sigs

kinds1,gassign1,scales1,gdefs1,ng1,sigs1=classify(exprs1,xkeys,None)
def bounds_of(vec,varkeys,ubounds):
    ub=vec[-1]
    for i,k in enumerate(varkeys):
        coef=vec[i]
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        ub+=max(coef*lo,coef*hi)
    return max(F(0),ub)
ub1={g:bounds_of(v,xkeys,{k:F(1) for k in xkeys}) for g,v in gdefs1.items()}
varkeys2=xkeys+[('g',1,g) for g in range(ng1)]
ubounds2={('x',i):F(1) for i in range(16)}; ubounds2.update({('g',1,g):ub1[g] for g in range(ng1)})
# count cross vs single groups at layer 1
cross1=0; sA=0; sB=0
for s,m in sigs1.items():
    na=sum(1 for u in m if u[0]=='A'); nb=len(m)-na
    if na>0 and nb>0: cross1+=1
    elif na>0: sA+=1
    else: sB+=1
print('layer1 sig groups: cross',cross1,'A-only',sA,'B-only',sB)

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
kinds2,gassign2,scales2,gdefs2,ng2,sigs2=classify(exprs2,varkeys2,ubounds2)
cross2=0; sA=0; sB=0
for s,m in sigs2.items():
    na=sum(1 for u in m if u[0]=='A'); nb=len(m)-na
    if na>0 and nb>0: cross2+=1
    elif na>0: sA+=1
    else: sB+=1
print('layer2 sig groups: cross',cross2,'A-only',sA,'B-only',sB)
