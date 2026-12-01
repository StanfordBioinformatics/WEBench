# WHY: Restrict pairing to groups within the same layer (Δ only defined there); handle excess terms with their own interval bounds.
import numpy as np
from math import gcd
from fractions import Fraction as F
from collections import defaultdict

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
def sig(vec):
    d=1
    for f in vec: d=d*f.denominator//gcd(d,f.denominator)
    ints=[int(f*d) for f in vec]
    g=0
    for v in ints: g=gcd(g,abs(v))
    if g==0: return tuple([0]*len(vec))
    return tuple(v//g for v in ints)
def split2(f):
    n=f.numerator; dd=f.denominator; p=0
    while n%2==0: n//=2; p+=1
    while dd%2==0: dd//=2; p-=1
    return F(n,dd),p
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
def classify(exprs,varkeys,ubounds):
    kinds={};gassign={};scales={};gdefs={};rest=[]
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
    for s,members in sigs.items():
        first=next(i for i,v in enumerate(s) if v!=0)
        cs={}
        for u in members:
            d,c=exprs[u]
            vec=[d.get(k,F(0)) for k in varkeys]+[c]
            cs[u]=vec[first]/F(s[first])
        ps={};B=1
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
        grp=gcount;gcount+=1
        u0=members[0]
        s0=F(B//g)*F(2)**t
        gdefs[grp]=[F(v)*cs[u0]/s0 for v in s]
        for u in members:
            kinds[u]=2;gassign[u]=grp
            a,p=ps[u]
            scales[u]=F(oddints[u])*F(2)**(p+t)
    return kinds,gassign,scales,gdefs,gcount
exprs1={}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d={('x',j):F(float(W1[i,j])) for j in range(16) if W1[i,j]!=0}
        exprs1[(N,i)]=(d,F(float(b1[i])))
kinds1,gassign1,scales1,gdefs1,ng1=classify(exprs1,xkeys,None)
def e_bounds(vec,varkeys,ubf):
    lb=float(vec[-1]); ub=float(vec[-1])
    for i,k in enumerate(varkeys):
        c=vec[i]
        if k[0]=='x': lo,hi=-1.0,1.0
        else: lo,hi=0.0,ubf[k]
        if c>0: ub+=float(c)*hi; lb+=float(c)*lo
        else: ub+=float(c)*lo; lb+=float(c)*hi
    return lb,ub
ub1f={}
for g in range(ng1):
    lb,ub=e_bounds(gdefs1[g],xkeys,None); ub1f[('g',1,g)]=max(0.0,ub)
varkeys2=xkeys+[('g',1,g) for g in range(ng1)]
ubounds2={('x',i):F(1) for i in range(16)}
for g in range(ng1): ubounds2[('g',1,g)]=F(ub1f[('g',1,g)])
def build_layer(N,l,pk,pga,psc,prev_exprs,varkeys):
    Wm=net[N][f'W{l}']; bm=net[N][f'b{l}']
    exprs={}
    for i in range(Wm.shape[0]):
        acc={};const=F(float(bm[i]))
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
kinds2,gassign2,scales2,gdefs2,ng2=classify(exprs2,varkeys2,ubounds2)
ub2f={}
for g in range(ng2):
    lb,ub=e_bounds(gdefs2[g],varkeys2,ub1f); ub2f[('g',2,g)]=max(0.0,ub)
varkeys3=xkeys+[('g',1,g) for g in range(ng1)]+[('g',2,g) for g in range(ng2)]
ubounds3=dict(ubounds2)
for g in range(ng2): ubounds3[('g',2,g)]=F(ub2f[('g',2,g)])
ubf_all=dict(ub1f); ubf_all.update(ub2f)
exprs3=build_layer('A',3,kinds2,gassign2,scales2,exprs2,varkeys3)
exprs3.update(build_layer('B',3,kinds2,gassign2,scales2,exprs2,varkeys3))
kinds3,gassign3,scales3,gdefs3,ng3=classify(exprs3,varkeys3,ubounds3)
def out_expr(N):
    W4=net[N]['W4']; b4=net[N]['b4']
    acc={};const=F(float(b4[0]))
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
obj={}
for k in set(yA[0])|set(yB[0]):
    a=yA[0].get(k,F(0)); b=yB[0].get(k,F(0))
    if a!=b: obj[k]=F(a-b)
def get_e(l,g):
    vec = gdefs1[g] if l==1 else (gdefs2[g] if l==2 else gdefs3[g])
    vk = xkeys if l==1 else (varkeys2 if l==2 else varkeys3)
    return vec, vk
def delta_interval(p,q):
    l=p[1]
    vp,vk=get_e(l,p[2]); vq,_=get_e(l,q[2])
    lo=0.0; hi=0.0
    for i,kk in enumerate(vk):
        d=float(F(vq[i])-F(vp[i]))
        if d==0: continue
        if kk[0]=='x': a,b=-1.0,1.0
        else: a,b=0.0,ubf_all[kk]
        if d>0: hi+=d*b; lo+=d*a
        else: hi+=d*a; lo+=d*b
    d0=float(F(vq[-1])-F(vp[-1])); lo+=d0; hi+=d0
    return lo,hi
def group_interval(k):
    vec,vk=get_e(k[1],k[2])
    ubf = None if k[1]==1 else ubf_all
    lb,ub=e_bounds(vec,vk,ubf)
    return lb,ub

# pair within layer by |coef|
pairs=[]; excess=[]
byl=defaultdict(lambda: defaultdict(lambda: {'pos':[],'neg':[]}))
for k,c in obj.items():
    absl=float(abs(c))
    byl[k[1]][absl]['pos' if c>0 else 'neg'].append(k)
for l in byl:
    for c in byl[l]:
        P=byl[l][c]['pos']; Nn=byl[l][c]['neg']
        while P and Nn:
            best=None
            for p in P:
                for q in Nn:
                    lo,hi=delta_interval(p,q)
                    w=hi-lo
                    if best is None or w<best[0]: best=(w,p,q,lo,hi)
            w,p,q,lo,hi=best
            pairs.append((c,l,p,q,lo,hi))
            P.remove(p); Nn.remove(q)
        excess += [(c,l,k,'pos') for k in P]+[(c,l,k,'neg') for k in Nn]
print('pairs:',len(pairs),'excess:',len(excess))
up=0.0; lo_tot=0.0
widths=[]
for c,l,p,q,lo,hi in pairs:
    up += c*max(0.0,hi)
    lo_tot += c*min(0.0,lo)
    widths.append((c*max(hi,0.0),c,l,p,q,lo,hi))
for c,l,k,s in excess:
    lb,ub=group_interval(k)
    U=max(ub,0.0)
    if s=='pos': up+=c*U
    else: lo_tot-=c*U
    print('excess',s,float(c),k,'interval',[lb,ub])
print('TOTAL D bound: [',lo_tot,',',up,']')
widths.sort(key=lambda t:-t[0])
print('top pair potentials:')
for w,c,l,p,q,lo,hi in widths[:15]:
    print(f'  c={c:.4g} l={l} p={p} q={q} Δ∈[{lo:.6g},{hi:.6g}] pot={w:.4g}')
import pickle
pickle.dump([(c,l,p,q,lo,hi) for c,l,p,q,lo,hi in pairs],open('/work/pairs.pkl','wb'))
