# WHY: Allowed exact analysis (rule 2), domain splitting: within a small box around a good point,
# compute interval bounds per unit, encode both networks exactly (big-M ReLUs, binaries only for
# units whose sign is ambiguous inside the box), and maximize y_A - y_B exactly over that box
# with a MILP. Iterating this trust-region MILP hill-climbs the true difference function using
# weights only. Start from the best measured point (EXECUTE pass 3, index 4).
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}

def solve_box(center, radius, time_limit=60, maximize='A-B'):
    lo_x=np.clip(center-radius,-1.0,1.0); hi_x=np.clip(center+radius,-1.0,1.0)
    nvar=16
    rows=[]; rlb=[]; rub=[]
    def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
    zr={}; tvars={}; tres={}
    for net,(Ws,bs,W4,b4) in Nets.items():
        prev_t=None; prev_lo=None; prev_hi=None
        for l in range(3):
            W=Ws[l]; b=bs[l]
            if l==0:
                plo=lo_x; phi=hi_x; n_in=16; prev_idx=None
            else:
                plo=prev_lo; phi=prev_hi; n_in=256; prev_idx=prev_t
            lo=b+np.where(W>0,W@plo,W@phi)
            hi=b+np.where(W>0,W@phi,W@plo)
            t=[None]*256; tr_lo=np.zeros(256); tr_hi=np.zeros(256)
            for i in range(256):
                if hi[i]<=0:
                    t[i]=None; zr[net,l,i]=None; tr_lo[i]=0; tr_hi[i]=0
                elif lo[i]>=0:
                    v=nvar; nvar+=1; t[i]=v; zr[net,l,i]=('lin',v)
                    tr_lo[i]=lo[i]; tr_hi[i]=hi[i]
                else:
                    zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                    t[i]=tv; zr[net,l,i]=('relu',zv,tv,bv,lo[i],hi[i])
                    M=-lo[i]; H=hi[i]
                    addrow({tv:1.0,zv:-1.0},0.0,np.inf)
                    addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
                    addrow({tv:1.0,bv:-H},-np.inf,0.0)
                    addrow({zv:1.0,bv:-H},-np.inf,0.0)
                    tr_lo[i]=0.0; tr_hi[i]=hi[i]
            if l>0:
                for i in range(256):
                    if t[i] is None: continue
                    zv=zr[net,l,i][1]; c={zv:-1.0}
                    for j in range(256):
                        w=W[i,j]
                        if w==0: continue
                        pj=prev_idx[j]
                        if pj is None: continue
                        c[pj]=c.get(pj,0.0)+w
                    addrow(c,-b[i],-b[i])
            else:
                for i in range(256):
                    if t[i] is None: continue
                    zv=zr[net,l,i][1]; c={zv:-1.0}
                    for j in range(16):
                        if W[i,j]!=0: c[j]=c.get(j,0.0)+W[i,j]
                    addrow(c,-b[i],-b[i])
            tvars[net,l]=t; tres[net,l]=(tr_lo,tr_hi)
            prev_t=t; prev_lo=tr_lo; prev_hi=tr_hi
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:16]=lo_x; ubv[:16]=hi_x
    integ=np.zeros(nvar)
    nbin=0
    for k,v in zr.items():
        if v is None: continue
        if v[0]=='lin': lbv[v[1]]=v[3] if False else 0; ubv[v[1]]=0
    # recompute properly
    for (net,l,i),v in zr.items():
        if v is None: continue
        if v[0]=='lin':
            lo,hi=tres[net,l][0][i],tres[net,l][1][i]
            lbv[v[1]]=lo; ubv[v[1]]=hi
        else:
            _,zv,tv,bv,lo,hi=v
            lbv[zv]=lo; ubv[zv]=hi
            lbv[tv]=0.0; ubv[tv]=hi
            lbv[bv]=0.0; ubv[bv]=1.0; integ[bv]=1; nbin+=1
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows):
        for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
    A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
    cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
    cobj=np.zeros(nvar)
    sgn=1.0 if maximize=='A-B' else -1.0
    const=sgn*(Nets['A'][3]-Nets['B'][3])
    for i in range(256):
        tA=tvars['A',2][i]
        if tA is not None: cobj[tA]+=sgn*Nets['A'][2][i]
        tB=tvars['B',2][i]
        if tB is not None: cobj[tB]-=sgn*Nets['B'][2][i]
    res=milp(c=-cobj,constraints=cons,integrality=integ,bounds=Bounds(lbv,ubv),
             options={'time_limit':time_limit,'mip_rel_gap':0.0})
    if res.x is None: return None,None,nbin
    x=res.x[:16]
    return x, const+float(cobj@res.x), nbin

X=np.load('/work/xlp_inputs.npy')
best=X[4].copy()
print('start point',np.round(best,5))
cur=best; rad=0.15
val=None
for it in range(6):
    x,v,nb=solve_box(cur,rad,time_limit=90)
    if x is None:
        print('iter',it,'no solution'); break
    print('iter',it,'radius',rad,'binaries',nb,'MILP max D =',v,'x=',np.round(x,5))
    cur=x; rad=max(0.05,rad*0.7)
np.save('/work/trust_x.npy',cur)
print('final candidate',np.round(cur,6))
