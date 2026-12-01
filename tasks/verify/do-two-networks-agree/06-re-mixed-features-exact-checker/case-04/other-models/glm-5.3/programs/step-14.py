# WHY: Debug the MILP encoding (allowed weight-only analysis): LP relaxation feasibility check
# for network A alone with x fixed at several points. If the relaxation is infeasible, the
# constraint construction has a bug to find.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

z=np.load('/work/_public.npz')
nets={}
for net in ('A','B'):
    nets[net]={'W':[np.array(z[f'{net}_W{l}'],float) for l in (1,2,3)],
               'b':[np.array(z[f'{net}_b{l}'],float) for l in (1,2,3)]}

def build(net, xfix=None):
    nvar=16
    info={}; rows=[]; rlb=[]; rub=[]
    def addrow(coeffs, lo, hi):
        rows.append(coeffs); rlb.append(lo); rub.append(hi)
    tvars=[[],[],[]]
    W=nets[net]['W']; B=nets[net]['b']
    prev_tlo=prev_thi=None
    for l in range(3):
        Wl=W[l]; bl=B[l]
        if l==0:
            s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
        else:
            lo=np.empty(256); hi=np.empty(256)
            for i in range(256):
                w=Wl[i]
                lo[i]=bl[i]+np.where(w>0,w*prev_tlo,w*prev_thi).sum()
                hi[i]=bl[i]+np.where(w>0,w*prev_thi,w*prev_tlo).sum()
        tl=[]; tlo_l=np.zeros(256); thi_l=np.zeros(256)
        for i in range(256):
            if hi[i]<=0:
                tl.append(None); info[(l,i)]=dict(kind='dead',lo=0.0,hi=0.0)
            elif lo[i]>=0>=0 and lo[i]>=0:
                v=nvar; nvar+=1
                tl.append(v); tlo_l[i]=lo[i]; thi_l[i]=hi[i]
                info[(l,i)]=dict(kind='lin',z=v,t=v,lo=lo[i],hi=hi[i])
            else:
                zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                tl.append(tv); tlo_l[i]=0.0; thi_l[i]=hi[i]
                M0=-lo[i]; H=hi[i]
                info[(l,i)]=dict(kind='relu',z=zv,t=tv,b=bv,lo=lo[i],hi=hi[i])
                addrow({tv:1.0,zv:-1.0},0.0,np.inf)
                addrow({tv:1.0,zv:-1.0,bv:M0},-np.inf,M0)
                addrow({tv:1.0,bv:H},-np.inf,H)
                addrow({zv:1.0,bv:H},-np.inf,H)
                addrow({zv:1.0,bv:M0},0.0,np.inf)
        tvars[l]=tl
        prev_tlo=tlo_l; prev_thi=thi_l
    for l in range(3):
        Wl=W[l]; bl=B[l]
        for i in range(256):
            d=info[(l,i)]
            if d['kind']=='dead': continue
            zv=d['z']; c={zv:-1.0}
            if l==0:
                for j in range(16):
                    if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
            else:
                for j in range(256):
                    w=Wl[i,j]
                    if w==0: continue
                    tv=tvars[l-1][j]
                    if tv is None: continue
                    c[tv]=c.get(tv,0.0)+w
            addrow(c, bl[i], bl[i])
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:16]=-1.0; ubv[:16]=1.0
    for (l,i),d in info.items():
        if d['kind']=='lin':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
        elif d['kind']=='relu':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
            lbv[d['t']]=0.0; ubv[d['t']]=d['hi']
            lbv[d['b']]=0.0; ubv[d['b']]=1.0
    if xfix is not None:
        lbv[:16]=xfix; ubv[:16]=xfix
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows):
        for k,v in crow.items():
            data.append(v); ri.append(r); ci.append(k)
    A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
    return A,np.array(rlb,dtype=float),lbv,ubv,nvar

A,b,lbv,ubv,nvar=build('A')
print('A-net nvar',nvar,'rows',A.shape[0])
for xf in [0.0,1.0,-1.0]:
    A2,b2,l2,u2,n2=build('A',xf)
    res=linprog(np.zeros(n2), A_eq=A2.tocsc(), b_eq=b2, bounds=list(zip(l2,u2)), method='highs')
    print('x fixed at',xf,'status',res.status,res.message)
