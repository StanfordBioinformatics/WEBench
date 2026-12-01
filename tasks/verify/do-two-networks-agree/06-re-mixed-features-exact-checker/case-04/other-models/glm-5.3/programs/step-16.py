# WHY: Allowed exact analysis (rule 2): build the same big-M model but check the LP RELAXATION
# feasibility with a proper A_ub encoding, plus a tiny 1-unit sanity network, to find whether
# the infeasibility comes from the encoding or from HiGHS handling of bounds.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

z=np.load('/work/_public.npz')
nets={}
for net in ('A','B'):
    nets[net]={'W':[np.array(z[f'{net}_W{l}'],float) for l in (1,2,3)],
               'b':[np.array(z[f'{net}_b{l}'],float) for l in (1,2,3)],
               'W4':np.array(z[f'{net}_W4'],float).ravel(),
               'b4':float(np.array(z[f'{net}_b4'])[0])}

def build(xfix=None, netsel=('A','B')):
    nvar=16
    info={}; aurows=[]; aub=[]; eqrows=[]; eqb=[]
    def addrow(coeffs, lo, hi):
        if lo==hi:
            eqrows.append(coeffs); eqb.append(lo)
        else:
            if lo!=-np.inf:
                aurows.append({k:-v for k,v in coeffs.items()}); aub.append(-lo)
            if hi!=np.inf:
                aurows.append(dict(coeffs)); aub.append(hi)
    tvars={n:[[],[],[]] for n in netsel}
    for net in netsel:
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
                    tl.append(None); info[(net,l,i)]=dict(kind='dead',lo=0.0,hi=0.0)
                elif lo[i]>=0:
                    v=nvar; nvar+=1
                    tl.append(v); tlo_l[i]=lo[i]; thi_l[i]=hi[i]
                    info[(net,l,i)]=dict(kind='lin',z=v,t=v,lo=lo[i],hi=hi[i])
                else:
                    zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                    tl.append(tv); tlo_l[i]=0.0; thi_l[i]=hi[i]
                    M0=-lo[i]; H=hi[i]
                    info[(net,l,i)]=dict(kind='relu',z=zv,t=tv,b=bv,lo=lo[i],hi=hi[i])
                    addrow({tv:1.0,zv:-1.0},0.0,np.inf)
                    addrow({tv:1.0,zv:-1.0,bv:-M0},-np.inf,0.0)   # t <= z + M0(1-b) -> t - M0 b <= z... careful
                    addrow({tv:1.0,bv:-H},-np.inf,0.0)
                    addrow({zv:1.0,bv:-H},-np.inf,0.0)
            tvars[net][l]=tl
            prev_tlo=tlo_l; prev_thi=thi_l
    for net in netsel:
        W=nets[net]['W']; B=nets[net]['b']
        for l in range(3):
            Wl=W[l]; bl=B[l]
            for i in range(256):
                d=info[(net,l,i)]
                if d['kind']=='dead': continue
                zv=d['z']; c={zv:-1.0}
                if l==0:
                    for j in range(16):
                        if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
                else:
                    for j in range(256):
                        w=Wl[i,j]
                        if w==0: continue
                        tv=tvars[net][l-1][j]
                        if tv is None: continue
                        c[tv]=c.get(tv,0.0)+w
                addrow(c, bl[i], bl[i])
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:16]=-1.0; ubv[:16]=1.0
    if xfix is not None:
        lbv[:16]=xfix; ubv[:16]=xfix
    for (net,l,i),d in info.items():
        if d['kind']=='lin':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
        elif d['kind']=='relu':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
            lbv[d['t']]=0.0; ubv[d['t']]=d['hi']
            lbv[d['b']]=0.0; ubv[d['b']]=1.0
    return info,tvars,nvar,aurows,aub,eqrows,eqb,lbv,ubv

info,tvars,nvar,aurows,aub,eqrows,eqb,lbv,ubv=build(0.0)
def tomat(rows_,n):
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows_):
        for k,v in crow.items():
            data.append(v); ri.append(r); ci.append(k)
    return sparse.csr_matrix((data,(ri,ci)),shape=(len(rows_),n))
Aub=tomat(aurows,nvar); Aeq=tomat(eqrows,nvar)
print('nvar',nvar,'ub rows',Aub.shape[0],'eq rows',Aeq.shape[0])
res=linprog(np.zeros(nvar),A_ub=Aub.tocsc(),b_ub=np.array(aub),
            A_eq=Aeq.tocsc(),b_eq=np.array(eqb),
            bounds=list(zip(lbv,ubv)),method='highs')
print('LP relax at x=0:',res.status,res.message)
