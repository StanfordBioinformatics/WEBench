# WHY: Debug the encoding on the toy network (my own constructed weights, allowed): set x=0,
# compute the true ReLU values, and check every generated row against that assignment to find
# the contradictory constraint.
import numpy as np
from scipy import sparse
rng=np.random.default_rng(0)
W1=rng.normal(size=(4,3)); b1=rng.normal(size=4)
W2=rng.normal(size=(2,4)); b2=rng.normal(size=2)
Ws=[W1,W2]; bs=[b1,b2]

# re-run the same build code
def build(Ws,bs):
    L=len(Ws); n_in=Ws[0].shape[1]
    nvar=n_in; au=[]; aub=[]; eq=[]; eqb=[]
    def row(c,lo,hi):
        if lo==hi: eq.append(c); eqb.append(lo)
        else:
            if hi!=np.inf: au.append(dict(c)); aub.append(hi)
            if lo!=-np.inf: au.append({k:-v for k,v in c.items()}); aub.append(-lo)
    tv_all=[]; zinfo={}
    prev_lo=prev_hi=None
    for l in range(L):
        Wl=Ws[l]; bl=bs[l]; n=len(bl)
        if l==0:
            s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
        else:
            lo=bl+np.where(Wl>0,Wl*prev_lo,Wl*prev_hi).sum(axis=1)
            hi=bl+np.where(Wl>0,Wl*prev_hi,Wl*prev_lo).sum(axis=1)
        tvl=[]; tlo=np.zeros(n); thi=np.zeros(n)
        for i in range(n):
            if hi[i]<=0:
                tvl.append(None); zinfo[(l,i)]=('dead',None,None)
            elif lo[i]>=0:
                v=nvar; nvar+=1; tvl.append(v); tlo[i]=lo[i]; thi[i]=hi[i]
                zinfo[(l,i)]=('lin',v,lo[i],hi[i],v)
            else:
                zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                tvl.append(tv); thi[i]=hi[i]
                M0=-lo[i]; H=hi[i]
                zinfo[(l,i)]=('relu',zv,lo[i],hi[i],tv,bv)
                row({tv:1.0,zv:-1.0},0.0,np.inf)
                row({tv:1.0,zv:-1.0},-np.inf,M0)
                row({tv:1.0,zv:-1.0,bv:-M0},-np.inf,0.0)
                row({tv:1.0,bv:-H},-np.inf,0.0)
                row({zv:1.0,bv:-H},-np.inf,0.0)
        tv_all.append(tvl); prev_lo=tlo; prev_hi=thi
    for l in range(L):
        Wl=Ws[l]; bl=bs[l]; n=len(bl)
        for i in range(n):
            k=zinfo[(l,i)]
            if k[0]=='dead': continue
            zv=k[1]; c={zv:-1.0}
            if l==0:
                for j in range(n_in):
                    if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
            else:
                for j in range(n):
                    w=Wl[i,j]
                    if w==0: continue
                    t=tv_all[l-1][j]
                    if t is None: continue
                    c[t]=c.get(t,0.0)+w
            row(c,bl[i],bl[i])
    return nvar,au,aub,eq,eqb,zinfo,tv_all

nvar,au,aub,eq,eqb,zinfo,tv_all=build(Ws,bs)
# true values at x=0
x=np.zeros(3)
h_prev=x; vals=[]
for l in range(2):
    zl=Ws[l]@h_prev+bs[l]
    hl=np.maximum(zl,0)
    vals.append((zl,hl)); h_prev=hl
assign={j:x[j] for j in range(3)}
for l in range(2):
    for i in range(len(bs[l])):
        k=zinfo[(l,i)]
        if k[0]=='dead': continue
        zv,lo,hi,tv,bv=(k[1],k[2],k[3],k[4],k[5]) if k[0]=='relu' else (k[1],k[2],k[3],k[1],None)
        z=vals[l][0][i]; t=vals[l][1][i]
        assign[zv]=z
        if k[0]=='lin':
            pass
        else:
            assign[tv]=t; assign[bv]=1.0 if z>0 else 0.0
# check rows
bad=0
for r,(crow,ubv_) in enumerate(zip(au,aub)):
    s=sum(v*assign.get(k,0.0) for k,v in crow.items())
    if s>ubv_+1e-9:
        bad+=1
        if bad<6: print('UB violated row',r,crow,'sum',s,'ub',ubv_)
for r,(crow,bv_) in enumerate(zip(eq,eqb)):
    s=sum(v*assign.get(k,0.0) for k,v in crow.items())
    if abs(s-bv_)>1e-9:
        bad+=1
        if bad<6: print('EQ violated row',r,crow,'sum',s,'rhs',bv_)
print('violated rows:',bad)
print('zinfo',zinfo)
print('bounds lo/hi per unit:')
for l in range(2):
    Wl=Ws[l]; bl=bs[l]
    if l==0:
        s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
    print('layer',l,'lo',lo if l==0 else '', 'hi', hi if l==0 else '')
