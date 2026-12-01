# WHY: Formulate the two networks and their discrepancy as one whole-box MILP,
# adding valid paired-ReLU inequalities. The solver searches activation regions,
# not a behavior-scored collection of pointwise network runs.
import os, textwrap
code=r'''
import os, math, pickle, time
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.optimize import milp, Bounds, LinearConstraint
from fractions import Fraction
from certify import bound

def make():
    S=pickle.load(open("/work/state.pkl","rb"))
    R=pickle.load(open("/work/refinement.pkl","rb"))
    P=pickle.load(open("/work/alignment.pkl","rb"))
    layers=S["layers"]
    ns=[len(L["definitions"]) for L in layers]
    offsets=[16,16+ns[0],16+ns[0]+ns[1]]
    nv=16+sum(ns)
    uppers=[layers[0]["us"],R["u2"]]
    uppers.append([max(0,bound(e,uppers[0]+uppers[1])[1])
                   for e in layers[2]["definitions"]])
    allu=sum(uppers,[])
    scales=np.ones(nv)
    for j,u in enumerate(allu,16):
        scales[j]=float(2**max(0,int(u).bit_length()-1))
    lows=[]; highs=[]; bins={}; nbin=0
    for l,L in enumerate(layers):
        low=[]; high=[]
        prev=sum(uppers[:l],[])
        for k,e in enumerate(L["definitions"]):
            lo,hi=bound(e,prev)
            hi=min(hi,uppers[l][k])
            low.append(lo);high.append(hi)
            if lo<0<hi:
                bins[(l,k)]=nv+nbin; nbin+=1
        lows.append(low);highs.append(high)
    total=nv+nbin
    vlo=np.zeros(total);vhi=np.ones(total)
    vlo[:16]=-1
    for j,u in enumerate(allu,16):vhi[j]=u/scales[j]
    integ=np.zeros(total,dtype=np.uint8);integ[nv:]=1
    rows=[];cols=[];vals=[];cl=[];cu=[]
    def add(row,lo=-np.inf,hi=np.inf):
        idx=len(cl)
        for j,v in row.items():
            if v:
                rows.append(idx);cols.append(j);vals.append(float(v))
        cl.append(float(lo));cu.append(float(hi))
    def summ(*parts):
        out={}
        for fac,p in parts:
            for j,v in p.items():out[j]=out.get(j,0.0)+fac*v
        return {j:v for j,v in out.items() if v}
    for l,L in enumerate(layers):
        for k,e in enumerate(L["definitions"]):
            yi=offsets[l]+k; ts=scales[yi]
            lo=lows[l][k]/ts;hi=highs[l][k]/ts
            a={j:float(v)*scales[j]/ts for j,v in enumerate(e[:-1]) if v}
            b=float(e[-1])/ts
            if hi<=0:continue
            ye=summ((1,{yi:1}),(-1,a))
            if lo>=0:
                add(ye,b,b);continue
            bi=bins[(l,k)]
            add(ye,lo=b)
            add(summ((1,ye),(-lo,{bi:1})),hi=b-lo)
            add({yi:1,bi:-hi},hi=0)
    # Ordered second-layer pairs and small difference bounds.
    for kb,(ka,r) in R["mapping"].items():
        if ka==kb:continue
        assert r==1
        ia=offsets[1]+ka;ib=offsets[1]+kb;ts=max(scales[ia],scales[ib])
        dout={ia:scales[ia]/ts,ib:-scales[ib]/ts}
        de={j:float(v)*scales[j]/ts for j,v in enumerate(R["residuals"][ka][:-1]) if v}
        dc=float(R["residuals"][ka][-1])/ts
        cap=P["D2"][ka]/ts
        rawcap=sum(v*u for v,u in zip(R["residuals"][ka][16:-1],uppers[0]))/ts
        add(dout,lo=0,hi=cap)
        add(summ((1,dout),(-1,de)),hi=dc)
        ba=bins[(1,ka)];bb=bins[(1,kb)]
        add({bb:1,ba:-1},hi=0)
        add(summ((1,dout),(-cap,{ba:1})),hi=0)
        add(summ((1,dout),(-1,de),(-rawcap,{bb:1})),lo=dc-rawcap)
    # Coupling inequalities for paired third-layer ReLUs.
    for ka,kb,r,dl,du in P["pair_info"]:
        assert r==1
        ia=offsets[2]+ka;ib=offsets[2]+kb;ts=max(scales[ia],scales[ib])
        dout={ia:scales[ia]/ts,ib:-scales[ib]/ts}
        a=layers[2]["definitions"][ka];b=layers[2]["definitions"][kb]
        de={j:float(av-bv)*scales[j]/ts for j,(av,bv) in enumerate(zip(a[:-1],b[:-1])) if av!=bv}
        dc=float(a[-1]-b[-1])/ts
        dl=float(dl)/ts;du=float(du)/ts
        add(dout,lo=dl,hi=du)
        if dl<0<du:
            alpha=du/(du-dl);beta=-dl/(du-dl)
            add(summ((1,dout),(-alpha,de)),hi=alpha*(dc-dl))
            add(summ((1,dout),(-beta,de)),lo=beta*(dc-du))
        elif dl>=0:
            add(dout,lo=0)
            add(summ((1,dout),(-1,de)),hi=dc)
        else:
            add(dout,hi=0)
            add(summ((1,dout),(-1,de)),lo=dc)
        ba=bins[(2,ka)];bb=bins[(2,kb)]
        add(summ((1,dout),(-du,{ba:1})),hi=0)
        add(summ((1,dout),(-dl,{bb:1})),lo=0)
        add(summ((1,dout),(-1,de),(-dl,{ba:1})),hi=dc-dl)
        add(summ((1,dout),(-1,de),(-du,{bb:1})),lo=dc-du)
    delta=np.zeros(total)
    delta[:nv]=np.array(S["delta"][0,:-1],dtype=float)/S["od"]*scales
    const=float(S["delta"][0,-1])/S["od"]
    M=coo_matrix((vals,(rows,cols)),shape=(len(cl),total)).tocsr()
    model=dict(M=M,cl=np.array(cl),cu=np.array(cu),vlo=vlo,vhi=vhi,integ=integ,
               delta=delta,const=const,scales=scales,nv=nv,offsets=offsets)
    pickle.dump(model,open("/work/joint_milp.pkl","wb"))
    print("Joint model:",total,"variables,",nbin,"binary,",M.shape[0],"constraints,",M.nnz,"nonzeros",flush=True)
    return model

def solve(sign=1, seconds=120, target=1.1):
    from scipy.sparse import vstack
    D=pickle.load(open("/work/joint_milp.pkl","rb"))
    M=vstack([D["M"],csr_matrix((sign*D["delta"])[None,:])]).tocsr()
    lower=np.r_[D["cl"],target-sign*D["const"]]
    upper=np.r_[D["cu"],np.inf]
    r=milp(np.zeros(len(D["delta"])),integrality=D["integ"],
           bounds=Bounds(D["vlo"],D["vhi"]),
           constraints=LinearConstraint(M,lower,upper),
           options={"time_limit":seconds,"mip_rel_gap":0.0,"threads":2,"disp":True})
    print("Solver:",r.message,flush=True)
    print("Reported objective:",r.fun,"dual:",getattr(r,"mip_dual_bound",None),flush=True)
    if r.x is not None:
        np.save(f"/work/milp_witness_{sign}.npy",r.x[:16][None,:])
        pickle.dump(r,open(f"/work/milp_result_{sign}.pkl","wb"))
        print("Witness:",r.x[:16].tolist(),flush=True)
    return r

if __name__=="__main__":
    make()
    solve(1,150,1.1)
'''
open("/work/joint_milp.py","w").write(code)
import sys
sys.path.insert(0,"/work")
exec(compile(code,"/work/joint_milp.py","exec"),{"__name__":"__main__"})
