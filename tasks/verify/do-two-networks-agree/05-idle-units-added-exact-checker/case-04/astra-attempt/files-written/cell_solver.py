
import numpy as np,pickle,time
from scipy.optimize import linprog,milp,Bounds,LinearConstraint
from scipy import sparse

def verify_cell(seedid=0,mask=0,limit=90,target=1.25,build_only=False):
    m=pickle.load(open("/work/milp_model.pkl","rb"))
    E,b=m["E"],m["b"]; ns=m["ngs"]; nr1=ns[0]; nr2=sum(ns[:2]); N=m["N"]
    n1=16+nr1;n2=16+nr2
    # Global convex LP whose strict-positive epigraph objective makes every first-layer value exact.
    epA=np.c_[E[:nr1,:16],-np.eye(nr1)]
    c=np.r_[np.zeros(16),np.ones(nr1)]
    if seedid:
        seeds=pickle.load(open("/work/lp_caps.pkl","rb"))
        sym=pickle.load(open("/work/symbolic.pkl","rb"))
        unit=seeds[(seedid-1)%len(seeds)]["unit"]
        g=int(sym["groups"]["A"][1,unit]);r=nr1+g
        c=-E[r,:n1].copy(); c[16:]+=1e-6
        assert np.all(c[16:]>0)
    sol=linprog(c,A_ub=epA,b_ub=-b[:nr1],
                bounds=[(-1,1)]*16+[(0,u) for u in m["U"][:nr1]],method="highs",options={"threads":2})
    assert sol.success
    pos=sol.x[16:];neg=sol.ineqlin.residual
    phase=pos>neg
    ambiguous=(pos+neg)<1e-7
    if mask==0:phase[ambiguous]=False
    elif mask==1:phase[ambiguous]=True
    else:
        direction=np.zeros(16);direction[(mask-2)//2%16]=1 if mask%2==0 else -1
        phase[ambiguous]=(E[:nr1,:16]@direction)[ambiguous]>0
    print("cell",seedid,mask,"first-layer boundary hyperplanes",int(sum(ambiguous)),flush=True)
    sgn=1-2*phase.astype(int)
    cellA=sgn[:,None]*E[:nr1,:16];cellb=-sgn*b[:nr1]
    R1=np.zeros((n1,17));R1[:16,1:]=np.eye(16)
    for r in range(nr1):
        if phase[r]:
            R1[16+r,0]=b[r];R1[16+r,1:]=E[r,:16]
    # Second-layer preactivations are affine in the input throughout this cell.
    P2=E[nr1:nr2,:n1]@R1;P2[:,0]+=b[nr1:nr2]
    L2=[];U2=[]
    for pre in P2:
        lo=linprog(pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,method="highs",options={"threads":2})
        hi=linprog(-pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,method="highs",options={"threads":2})
        if not (lo.success and hi.success):
            print("empty or numerically unresolved cell",lo.message,hi.message,flush=True);return None
        L2.append(pre[0]+lo.fun-1e-9);U2.append(max(0,pre[0]-hi.fun+1e-9))
    L2=np.array(L2);U2=np.array(U2)
    free2=np.where((L2<0)&(U2>0))[0].tolist()
    nv2=16+len(free2)
    R2=np.zeros((n2,1+nv2));R2[:n1,:17]=R1
    v2={r:16+j for j,r in enumerate(free2)}
    for r,pre in enumerate(P2):
        if L2[r]>=0:R2[n1+r,:17]=pre
        elif r in v2:R2[n1+r,1+v2[r]]=1
    lpA=np.pad(cellA,((0,0),(0,nv2-16))).tolist();lpb=cellb.tolist()
    for r in free2:
        pre=P2[r];j=v2[r]
        v=np.zeros(nv2);v[:16]=pre[1:];v[j]-=1
        lpA.append(v);lpb.append(-pre[0])
        q=U2[r]/(U2[r]-L2[r])
        v=np.zeros(nv2);v[:16]=-q*pre[1:];v[j]+=1
        lpA.append(v);lpb.append(q*(pre[0]-L2[r]))
    cut2=3*len(m["delta2"])
    cc=m["C"][:cut2,:n2]@R2
    lpA=np.vstack([np.array(lpA),cc[:,1:]]);lpb=np.r_[lpb,m["cb"][:cut2]-cc[:,0]]
    lpA=sparse.csr_matrix(lpA)
    bound2=[(-1,1)]*16+[(0,U2[r]) for r in free2]
    P3=E[nr2:,:n2]@R2;P3[:,0]+=b[nr2:]
    L3=[];U3=[]
    for pre in P3:
        lo=linprog(pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,method="highs",options={"threads":2})
        hi=linprog(-pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,method="highs",options={"threads":2})
        assert lo.success and hi.success
        L3.append(pre[0]+lo.fun-1e-9);U3.append(max(0,pre[0]-hi.fun+1e-9))
    L3=np.array(L3);U3=np.array(U3)
    free3=np.where((L3<0)&(U3>0))[0].tolist()
    nv=nv2+len(free3)
    R=np.zeros((N,1+nv));R[:n2,:1+nv2]=R2
    v3={r:nv2+j for j,r in enumerate(free3)}
    for r,pre in enumerate(P3):
        if L3[r]>=0:R[n2+r,:1+nv2]=pre
        elif r in v3:R[n2+r,1+v3[r]]=1
    objective=m["obj"]@R;objective[0]+=m["objconst"]
    C=m["C"]@R
    baseA=np.pad(cellA,((0,0),(0,nv-16)))
    baseb=cellb.copy()
    relus=[]
    for r in free2:
        pre=np.zeros(1+nv);pre[:17]=P2[r]
        relus.append((v2[r],pre,L2[r],U2[r]))
    for r in free3:
        pre=np.zeros(1+nv);pre[:1+nv2]=P3[r]
        relus.append((v3[r],pre,L3[r],U3[r]))
    AA=[row for row in baseA];rr=baseb.tolist()
    for j,pre,lo,up in relus:
        row=pre[1:].copy();row[j]-=1;AA.append(row);rr.append(-pre[0])
        q=up/(up-lo);row=-q*pre[1:];row[j]+=1
        AA.append(row);rr.append(q*(pre[0]-lo))
    AA=np.vstack([np.array(AA),C[:,1:]]);rr=np.r_[rr,m["cb"]-C[:,0]]
    bd=[(-1,1)]*16+[(0,U2[r]) for r in free2]+[(0,U3[r]) for r in free3]
    gaps=[]
    for sign in (1,-1):
        sol=linprog(-sign*objective[1:],A_ub=sparse.csr_matrix(AA),b_ub=rr,bounds=bd,method="highs",options={"threads":2})
        assert sol.success
        gaps.append(-sol.fun+sign*objective[0])
    print("ambiguous second/third",len(free2),len(free3),"LP discrepancy bounds",gaps,flush=True)
    if max(gaps)<target:return {"gaps":gaps,"witness":None}
    # Preserve cell model for later independent verification runs.
    nf=len(relus);nt=nv+nf
    AAm=[np.pad(row,(0,nf)) for row in baseA];rrm=baseb.tolist()
    for f,(j,pre,lo,up) in enumerate(relus):
        flag=nv+f
        row=np.zeros(nt);row[:nv]=pre[1:];row[j]-=1
        AAm.append(row);rrm.append(-pre[0])
        row=np.zeros(nt);row[j]=1;row[flag]=-up
        AAm.append(row);rrm.append(0.)
        row=np.zeros(nt);row[:nv]=-pre[1:];row[j]+=1;row[flag]=-lo
        AAm.append(row);rrm.append(pre[0]-lo)

    # Differential big-M constraints use the much smaller bounds on paired preactivation differences.
    fmap={n1+r:nv+j for j,r in enumerate(free2)}
    fmap.update({n2+r:nv+len(free2)+j for j,r in enumerate(free3)})
    def phase_expr(col):
        val=np.zeros(1+nt)
        if col in fmap:val[1+fmap[col]]=1
        elif col<n2:val[0]=1 if L2[col-n1]>=0 else 0
        else:val[0]=1 if L3[col-n2]>=0 else 0
        return val
    for layer,pairs in ((2,m["delta2"]),(3,m["delta3"])):
        for pair in pairs:
            ca,cb,k=pair[:3]
            if layer==2:
                pre=P2[ca-n1]-k*P2[cb-n1]
                low=linprog(pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,
                            method="highs",options={"threads":2})
                high=linprog(-pre[1:],A_ub=cellA,b_ub=cellb,bounds=[(-1,1)]*16,
                             method="highs",options={"threads":2})
                ld=max(0,pre[0]+low.fun-1e-9);ud=max(0,pre[0]-high.fun+1e-9)
            else:
                pre=P3[ca-n2]-k*P3[cb-n2]
                low=linprog(pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,
                            method="highs",options={"threads":2})
                high=linprog(-pre[1:],A_ub=lpA,b_ub=lpb,bounds=bound2,
                             method="highs",options={"threads":2})
                ld=max(pair[3],pre[0]+low.fun-1e-9);ud=min(pair[4],pre[0]-high.fun+1e-9)
            assert low.success and high.success
            ld=min(ld,0.);ud=max(ud,0.)
            outdelta=np.zeros(1+nt);outdelta[:1+nv]=R[ca]-k*R[cb]
            predelta=np.zeros(1+nt);predelta[:len(pre)]=pre
            pa=phase_expr(ca);pb=phase_expr(cb)
            cuts=[outdelta-ud*pa,-outdelta+ld*pb,
                  outdelta-predelta-ld*pa,-outdelta+predelta+ud*pb]
            cuts[2][0]+=ld
            cuts[3][0]-=ud
            for cut in cuts:
                AAm.append(cut[1:]);rrm.append(-cut[0])

    AAm=np.vstack([np.array(AAm),np.pad(C[:,1:],((0,0),(0,nf)))])
    rrm=np.r_[rrm,m["cb"]-C[:,0]]
    lb=np.r_[[z[0] for z in bd],np.zeros(nf)]
    ub=np.r_[[z[1] for z in bd],np.ones(nf)]
    intg=np.r_[np.zeros(nv),np.ones(nf)]
    out=np.r_[objective[1:],np.zeros(nf)]
    saved={"A":sparse.csc_matrix(AAm),"rhs":rrm,"lb":lb,"ub":ub,
           "integrality":intg,"out":out,"const":objective[0],"gaps":gaps,
           "phase":phase,"seedid":seedid,"mask":mask}
    sources=np.full(sum(ns),-1,dtype=int)
    sources[:nr1]=np.where(phase,-2,-1)
    for r in range(nr1,nr2):
        sources[r]=fmap[16+r] if 16+r in fmap else (-2 if L2[r-nr1]>=0 else -1)
    for r in range(nr2,sum(ns)):
        sources[r]=fmap[16+r] if 16+r in fmap else (-2 if L3[r-nr2]>=0 else -1)
    saved.update(R=R,phase_sources=sources)
    filename=f"/work/cell_{seedid}_{mask}.pkl"
    pickle.dump(saved,open(filename,"wb"))
    if build_only:return {"file":filename}
    for sign in sorted((1,-1),key=lambda s:-gaps[0 if s==1 else 1]):
        if gaps[0 if sign==1 else 1]<target:continue
        mat=sparse.vstack([saved["A"],sparse.csr_matrix((-sign*out)[None,:])],format="csc")
        rhs=np.r_[rrm,sign*objective[0]-target]
        tic=time.time()
        res=milp(np.zeros(nt),integrality=intg,bounds=Bounds(lb,ub),
             constraints=LinearConstraint(mat,-np.inf,rhs),
             options={"time_limit":limit,"mip_rel_gap":0.,"presolve":True,"threads":2})
        print("MIP sign",sign,"seconds",time.time()-tic,"status",res.status,res.message,flush=True)
        if res.x is not None:
            print("solver discrepancy",out@res.x+objective[0],flush=True)
            np.save("/work/cell_witness.npy",res.x[:16][None,:])
            pickle.dump(res,open("/work/cell_result.pkl","wb"))
            return {"gaps":gaps,"witness":res.x[:16]}
    return {"gaps":gaps,"witness":None}
