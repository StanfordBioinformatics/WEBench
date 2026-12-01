# WHY: Solve an exact restricted MILP for y_B - y_A >= 1.1, with small product bounds for paired ReLU differences.
from pathlib import Path
code=r'''
import numpy as np
from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import coo_matrix
def common_model(sign=-1,threshold=1.1):
    b=dict(np.load("/work/common_bounds.npz"))
    n1=len(b["C1"]); nm=len(b["CM"]); ng=len(b["pairs"])
    d1=16+n1; d=d1+nm
    lower=list(np.maximum(-1,b["xb"][:,0]-1e-9))
    upper=list(np.minimum(1,b["xb"][:,1]+1e-9))
    for lo,hi in ((b["lo1"],b["hi1"]),(b["loM"],b["hiM"])):
        lower.extend(np.maximum(0,lo));upper.extend(np.maximum(0,hi))
    lower.extend(np.minimum(0,b["dlo"]));upper.extend(np.maximum(0,b["dhi"]))
    integer=[0]*len(lower)
    rows=[];lbs=[];ubs=[]
    def add(row,lb=-np.inf,ub=np.inf):
        rows.append({int(k):float(v) for k,v in row.items() if v})
        lbs.append(lb);ubs.append(ub)
    def ed(e):
        return {int(j):float(e[j]) for j in np.flatnonzero(e)}
    zinfo=[]
    for layer,E,C,lo,hi,offset in (
        (1,b["E1"],b["C1"],b["lo1"],b["hi1"],16),
        (2,b["EM"],b["CM"],b["loM"],b["hiM"],d1)):
        for i in range(len(C)):
            if hi[i]<=0:continue
            h=offset+i
            row=ed(-E[i]);row[h]=1.
            if lo[i]>=0:add(row,C[i],C[i])
            else:
                z=len(lower);lower.append(0.);upper.append(1.);integer.append(1)
                zinfo.append((layer,i,z))
                add(row,C[i],np.inf)
                row2=row.copy();row2[z]=-lo[i]
                add(row2,-np.inf,C[i]-lo[i])
                add({h:1.,z:-hi[i]},-np.inf,0.)
    for e,c in zip(b["regionE"],b["regionC"]):
        add(ed(e),-c,np.inf)
    for j,(bg,ag) in enumerate(b["pairs"]):
        z=len(lower)
        zl=0.;zu=1.
        if b["lo3"][ag]>=0 or b["lo3"][bg]>=0:zl=1.
        if b["hi3"][ag]<=0 or b["hi3"][bg]<=0:zu=0.
        if zl>zu:raise RuntimeError("Shared sign region infeasible")
        lower.append(zl);upper.append(zu);integer.append(1)
        zinfo.append((3,j,z))
        for g in (ag,bg):
            row=ed(b["T3"][g]);row[z]=b["lo3"][g]
            add(row,b["lo3"][g]-b["Tc3"][g],np.inf)
            row=ed(b["T3"][g]);row[z]=-b["hi3"][g]
            add(row,-np.inf,-b["Tc3"][g])
        dl,du=b["dlo"][j],b["dhi"][j]
        v=d+j
        de=b["T3"][ag]-b["T3"][bg];dc=b["Tc3"][ag]-b["Tc3"][bg]
        add({v:1.,z:-dl},0.,np.inf)
        add({v:1.,z:-du},-np.inf,0.)
        row=ed(-de);row[v]=1.;row[z]=-du
        add(row,dc-du,np.inf)
        row=ed(-de);row[v]=1.;row[z]=-dl
        add(row,-np.inf,dc-dl)
    obj=np.zeros(len(lower))
    obj[:d]=b["direct"];obj[d:d+ng]=b["coef"]
    add(ed(sign*obj),threshold-sign*float(b["directc"]),np.inf)
    rr=[];cc=[];vv=[]
    for i,row in enumerate(rows):
        for j,v in row.items():rr.append(i);cc.append(j);vv.append(v)
    A=coo_matrix((vv,(rr,cc)),shape=(len(rows),len(lower))).tocsc()
    return -sign*obj,np.array(integer),Bounds(lower,upper),LinearConstraint(A,lbs,ubs),np.array(zinfo)
'''
Path("/work/common_model.py").write_text(code)
exec(code)
import time,numpy as np
from scipy.optimize import milp
c,integ,bnd,cons,zinfo=common_model()
print("Reduced MILP variables",len(c),"binary",integ.sum(),"constraints",cons.A.shape,
      "nonzeros",cons.A.nnz,flush=True)
t0=time.time()
res=milp(c,integrality=integ,bounds=bnd,constraints=cons,
         options={"time_limit":180.,"mip_rel_gap":0.1,"disp":False})
print("status",res.status,res.message,"elapsed",time.time()-t0)
print("objective",res.fun,"dual bound",getattr(res,"mip_dual_bound",None),
      "nodes",getattr(res,"mip_node_count",None))
if res.x is not None:
    np.save("/work/common_witness.npy",res.x[:16].reshape(1,16))
    np.save("/work/common_solution.npy",res.x)
    print("Saved solver witness:",res.x[:16])
np.save("/work/common_zinfo.npy",zinfo)
