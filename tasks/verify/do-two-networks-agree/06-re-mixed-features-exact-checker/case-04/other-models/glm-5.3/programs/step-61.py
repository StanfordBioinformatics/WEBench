# WHY: Debug (allowed): the trust-region MILP returned no solution; check whether the small-box
# model is feasible and print solver messages for one box.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
Nets={'A':([get('A_W1'),get('A_W2'),get('A_W3')],[get('A_b1'),get('A_b2'),get('A_b3')],get('A_W4').ravel(),float(get('A_b4')[0])),
      'B':([get('B_W1'),get('B_W2'),get('B_W3')],[get('B_b1'),get('B_b2'),get('B_b3')],get('B_W4').ravel(),float(get('B_b4')[0]))}
def unit_bounds(W,b,plo,phi):
    Wp=np.where(W>0,W,0.0); Wm=np.where(W<0,W,0.0)
    return b+Wp@plo+Wm@phi, b+Wp@phi+Wm@plo

def build(center,radius):
    lo_x=np.clip(center-radius,-1.0,1.0); hi_x=np.clip(center+radius,-1.0,1.0)
    nvar=16
    rows=[]; rlb=[]; rub=[]
    def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
    zr={}; tvars={}; tres={}
    for net,(Ws,bs,W4,b4) in Nets.items():
        prev_t=None; prev_lo=None; prev_hi=None
        for l in range(3):
            W=Ws[l]; b=bs[l]
            plo,phi=(lo_x,hi_x) if l==0 else (prev_lo,prev_hi)
            lo,hi=unit_bounds(W,b,plo,phi)
            t=[None]*256; tr_lo=np.zeros(256); tr_hi=np.zeros(256)
            for i in range(256):
                if hi[i]<=0:
                    t[i]=None; zr[net,l,i]=None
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
            if l==0:
                for i in range(256):
                    if t[i] is None: continue
                    zv=zr[net,l,i][1]; c={zv:-1.0}
                    for j in range(16):
                        if W[i,j]!=0: c[j]=c.get(j,0.0)+W[i,j]
                    addrow(c,-b[i],-b[i])
            else:
                for i in range(256):
                    if t[i] is None: continue
                    zv=zr[net,l,i][1]; c={zv:-1.0}
                    for j in range(256):
                        w=W[i,j]
                        if w==0: continue
                        pj=prev_t[j]
                        if pj is None: continue
                        c[pj]=c.get(pj,0.0)+w
                    addrow(c,-b[i],-b[i])
            tvars[net,l]=t; tres[net,l]=(tr_lo,tr_hi)
            prev_t=t; prev_lo=tr_lo; prev_hi=tr_hi
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:16]=lo_x; ubv[:16]=hi_x
    integ=np.zeros(nvar); nbin=0
    for (net,l,i),v in zr.items():
        if v is None: continue
        if v[0]=='lin':
            lbv[v[1]]=tres[net,l][0][i]; ubv[v[1]]=tres[net,l][1][i]
        else:
            _,zv,tv,bv,lo,hi=v
            lbv[zv]=lo; ubv[zv]=hi; lbv[tv]=0.0; ubv[tv]=hi
            lbv[bv]=0.0; ubv[bv]=1.0; integ[bv]=1; nbin+=1
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows):
        for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
    A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
    return nvar,A,np.array(rlb,dtype=float),np.array(rub,dtype=float),lbv,ubv,integ,tvars,nbin

X=np.load('/work/xlp_inputs.npy')
for rad in (0.2,0.1):
    nvar,A,rl,ru,lbv,ubv,integ,tvars,nbin=build(X[4],rad)
    print('radius',rad,'nvar',nvar,'bins',nbin)
    # feasibility with x fixed to the center
    lbv2=lbv.copy(); ubv2=ubv.copy()
    lbv2[:16]=X[4]; ubv2[:16]=X[4]
    res=milp(c=np.zeros(nvar),constraints=LinearConstraint(A,rl,ru),integrality=integ,
             bounds=Bounds(lbv2,ubv2),options={'time_limit':60})
    print('  fixed-x MILP status',res.status,res.message[:60])
    res2=milp(c=np.zeros(nvar),constraints=LinearConstraint(A,rl,ru),integrality=integ,
              bounds=Bounds(lbv,ubv),options={'time_limit':60})
    print('  free-x MILP status',res2.status,res2.message[:60])
