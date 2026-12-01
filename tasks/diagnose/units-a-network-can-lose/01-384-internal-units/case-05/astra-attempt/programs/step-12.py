# WHY: Recheck every exclusion with integer affine arithmetic and exact rational LP witness certificates.
import numpy as np, sympy as sp, json
from scipy.optimize import linprog
from scipy.linalg import qr
from sympy.polys.matrices import DomainMatrix
z=np.load("/work/source_weights.npz"); r=np.load("/work/reduced.npz")
regions=np.load("/work/region_state.npz")["regions"]
F=np.c_[z["W1"],z["b1"]]; C=z["W2"]; v=z["W3"][0]; R=r["R"]
lo,hi=z["lo"],z["hi"]
def scale_for(a):
    for k in range(40):
        if np.all(a*2**k==np.rint(a*2**k)): return 2**k
    raise ValueError
sf=scale_for(np.r_[F.ravel(),lo,hi]); sc=scale_for(C); sv=scale_for(v); spc=sf*sc
assert np.all(z["b2"]*spc==np.rint(z["b2"]*spc))
Fi=np.rint(F*sf).astype(np.int64); Ci=np.rint(C*sc).astype(np.int64)
vi=np.rint(v*sv).astype(np.int64); Ri=np.rint(R*sf).astype(np.int64)
loi=np.rint(lo*sf).astype(np.int64); hii=np.rint(hi*sf).astype(np.int64)
certs=[]; interior_certs=[]
def exact_vertex(res,Ai,bi,p):
    n=12
    A=Ai/sf; b=bi/sf
    ia=np.flatnonzero(res.ineqlin.residual<1e-7)
    il=np.flatnonzero(res.lower.residual<1e-7)
    iu=np.flatnonzero(res.upper.residual<1e-7)
    eye=np.eye(n,dtype=np.int64)*sf
    B=np.r_[Ai[ia],eye[il],eye[iu]]; rhs=np.r_[bi[ia],loi[il],hii[iu]]
    _,rr,piv=qr(B.astype(float).T,pivoting=True,mode="economic")
    if rr.shape[0]<n or abs(rr[n-1,n-1])<1e-9: return None
    num,den=DomainMatrix.from_Matrix(sp.Matrix(B[piv[:n]].tolist())).solve_den(
            DomainMatrix.from_Matrix(sp.Matrix(rhs[piv[:n]].tolist())))
    nums=np.array([int(t) for t in num.to_Matrix()],dtype=object); den=int(den)
    if den<0: nums=-nums; den=-den
    if not (np.all(Ai.astype(object)@nums<=bi.astype(object)*den)
            and np.all(sf*nums>=loi.astype(object)*den)
            and np.all(sf*nums<=hii.astype(object)*den)): return None
    val=sum(int(p[k])*nums[k] for k in range(12))+int(p[12])*den
    return nums,den,val
def exact_ff(pairs,Mi,Pi,anchors):
    # All following products are checked to fit int64.
    mxP=int(abs(Pi).max()); mxC=int(abs(Ci).max()); mxM=int(abs(Mi).max())
    assert 4*(mxP+2*mxC*mxM)*max(mxP,1)<2**63
    for j in anchors:
        if not len(pairs): break
        p=Pi[j]; pivot=int(np.argmax(abs(p))); a,b=pairs.T
        same=np.all(Pi*p[pivot]==Pi[:,pivot,None]*p,axis=1)&(Pi[:,pivot]!=0)
        assert sum(int(vi[l])*abs(int(Pi[l,pivot])) for l in np.flatnonzero(same))!=0
        match=np.ones((192,len(pairs)),bool)
        for k in range(13):
            if k==pivot: continue
            e=Pi[:,k]*p[pivot]-Pi[:,pivot]*p[k]
            d=Mi[:,k]*p[pivot]-Mi[:,pivot]*p[k]
            match&=(e[:,None]-Ci[:,a]*d[a]-(a!=b)*Ci[:,b]*d[b]==0)
            if not match.any(): break
        match&=(Pi[:,pivot,None]-Ci[:,a]*Mi[a,pivot]-(a!=b)*Ci[:,b]*Mi[b,pivot]!=0)
        pairs=pairs[np.any(match,axis=0)]
    return pairs
pairs=np.array([(i,j) for i in range(192) for j in range(i,192)])
ss=np.triu(np.ones((192,192),bool))
for rn,signs in enumerate(regions):
    si=signs.astype(np.int64)
    Ai=-si[:,None]*Ri[:,:12]; bi=si*Ri[:,12]
    A=Ai/sf; b=bi/sf
    # Exact strict-feasibility certificate for the entire activation cell.
    AM=np.r_[np.c_[A,np.sum(abs(A),axis=1)],
             np.c_[np.eye(12),np.ones(12)],np.c_[-np.eye(12),np.ones(12)]]
    bm=np.r_[b,hi,-lo]
    mr=linprog(np.r_[np.zeros(12),-1.],A_ub=AM,b_ub=bm,
               bounds=[(None,None)]*12+[(0,None)],method="highs")
    assert mr.success
    den0=2**40; nx=np.array([int(round(t*den0)) for t in mr.x[:12]],dtype=object)
    assert np.all(Ai.astype(object)@nx<bi.astype(object)*den0)
    assert np.all(sf*nx>loi.astype(object)*den0) and np.all(sf*nx<hii.astype(object)*den0)
    interior_certs.append({"region":rn,"numerators":[str(t) for t in nx],"denominator":den0})
    active=(si[r["gi"]]*r["scale"]>0)
    Mi=active[:,None]*Fi
    Pi=Ci@Mi; Pi[:,12]+=np.rint(z["b2"]*spc).astype(np.int64)
    P=Pi/spc
    low=[]; high=[]
    for j in range(192):
        low.append(linprog(P[j,:12],A_ub=A,b_ub=b,bounds=list(zip(lo,hi)),method="highs"))
        high.append(linprog(-P[j,:12],A_ub=A,b_ub=b,bounds=list(zip(lo,hi)),method="highs"))
    LB=np.array([a.fun+P[j,12] for j,a in enumerate(low)])
    UB=np.array([-a.fun+P[j,12] for j,a in enumerate(high)])
    verified={}
    def verify(j,side):
        key=(j,side)
        if key not in verified:
            cert=exact_vertex(high[j] if side==1 else low[j],Ai,bi,Pi[j])
            ok=cert is not None and (cert[2]>0 if side==1 else cert[2]<0)
            verified[key]=ok
            if ok:
                nn,dd,vv=cert
                certs.append({"region":rn,"row":j,"side":side,
                              "numerators":[str(t) for t in nn],"denominator":str(dd),
                              "objective_numerator":str(vv),"objective_scale":spc})
        return verified[key]
    cross=np.flatnonzero((LB < -1e-5)&(UB>1e-5))
    chosen=[j for j in [93,180,0,1,2,3,4] if j in cross]
    chosen += [int(j) for j in cross if j not in chosen][:8]
    anchors=[]
    if len(pairs):
        for j in chosen:
            p=Pi[j]; pivot=np.argmax(abs(p))
            same=np.all(Pi*p[pivot]==Pi[:,pivot,None]*p,axis=1)&(Pi[:,pivot]!=0)
            kink=sum(int(vi[l])*abs(int(Pi[l,pivot])) for l in np.flatnonzero(same))
            if kink and verify(j,1) and verify(j,-1): anchors.append(j)
        pairs=exact_ff(pairs,Mi,Pi,anchors)
    wt=vi[:,None]*Pi
    cancel=np.all(wt[:,None,:]+wt[None,:,:]==0,axis=2)&(vi[:,None]*vi[None,:]<0)
    need=ss&~cancel
    needs=np.any(need,axis=0)|np.any(need,axis=1)
    live=np.zeros(192,bool)
    for j in np.flatnonzero(needs&(UB>1e-5)):
        live[j]=verify(int(j),1)
    ss&=(~(live[:,None]|live[None,:]))|cancel
    print("certified region",rn,"first candidates",len(pairs),"second candidates",int(ss.sum()))
    if not len(pairs) and int(ss.sum())==56: break
assert len(pairs)==0
for j in [5,31,57,69,88,171,183]: ss[j,:]=False; ss[:,j]=False
expected={(11,11),(11,90),(11,129),(83,182),(90,90),(90,129),(129,129)}
assert set(map(tuple,np.argwhere(ss)))==expected
json.dump({"interior":interior_certs,"bounds":certs,"scales":[sf,sc,sv]},
          open("/work/region_certificates.json","w"))
print("Exact recheck complete:",len(interior_certs),"regions,",len(certs),"rational bound witnesses.")
