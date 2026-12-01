# WHY: Construct fixed candidates entirely from weight factorizations, box bounds, and feature mean/covariance.
import numpy as np, networkx as nx, json
from pathlib import Path
s=np.load("/work/source_arrays.npz"); st=np.load("/work/summaries.npz")
core=np.load("/work/core.npz"); cl=np.load("/work/classification.npz")
w,b,a,c=s["src_W"],s["src_b"],s["src_A"],s["src_c"]
T,C,ids,G=core["T"],core["C"],core["ids"],core["G"]
mu,cov=st["mean"],st["cov"]
ev,U=np.linalg.eigh(G); R=(U*np.sqrt(np.maximum(ev,1e-12)))@U.T
ev,Q=np.linalg.eigh(cov); root=(Q*np.sqrt(np.maximum(ev,1e-12)))@Q.T
X=T@R
def pair_info(i,j):
    ni,nj=np.linalg.norm(X[i]),np.linalg.norm(X[j])
    rho=X[i]@X[j]/ni/nj; sign=1 if rho>=0 else -1
    ci,cj=C[:,i],C[:,j]; co=ci@cj/np.linalg.norm(ci)/np.linalg.norm(cj)
    if abs(rho)<.5 or co<.15: return None
    M=np.outer(ci,X[i])+np.outer(cj,sign*X[j])
    val,vec=np.linalg.eigh(M@M.T)
    u=vec[:,-1]
    if u@(ci*ni+cj*nj)<0: u=-u
    v=u@(np.outer(ci,T[i])+np.outer(cj,sign*T[j]))
    ai,aj=np.linalg.norm(ci)*ni,np.linalg.norm(cj)*nj
    score=(max(val[-2],0)+(2*ai*aj/(ai+aj))**2*(1-abs(rho))**1.5)/12
    return score,u,v
reports=[]
configs=[("rank10",10,[108]),("rank11",11,[108]),("rank12",12,[108]),("rank12_drop124",12,[108,124])]
for name,r,inactive in configs:
    keep=[i for i in range(len(ids)) if int(ids[i]) not in inactive]
    n=len(keep); k=n-(84-r)
    graph=nx.Graph(); graph.add_nodes_from(range(n))
    data={}
    for p in range(n):
        for q in range(p):
            info=pair_info(keep[p],keep[q])
            if info is not None:
                data[(q,p)]=info
                graph.add_edge(q,p,weight=info[0])
    for dummy in range(n,n+n-2*k):
        for p in range(n): graph.add_edge(dummy,p,weight=0.)
    matching=nx.min_weight_matching(graph,weight="weight")
    pairs=sorted([tuple(sorted((p,q))) for p,q in matching if p<n and q<n])
    assert len(pairs)==k
    used={p for pq in pairs for p in pq}
    tt=[T[keep[p]].copy() for p in range(n) if p not in used]
    cc=[C[:,keep[p]].copy() for p in range(n) if p not in used]
    for p,q in pairs:
        score,u,v=data[(p,q)]
        tt.append(v); cc.append(u)
    pos=cl["positive"]
    rest=np.array([i for i in range(128) if i not in pos and i not in inactive])
    L=.5*a[:,rest]@w[rest]+a[:,pos]@w[pos]
    offset=c+.5*a[:,rest]@b[rest]+a[:,pos]@b[pos]
    uu,sv,_=np.linalg.svd(L@root,full_matrices=False)
    coef=uu[:,:r]; rows=coef.T@L
    Lr=coef@rows
    shifts=1.-(np.maximum(rows,0)@s["box_lo"]+np.minimum(rows,0)@s["box_hi"])
    outbias=offset+(L-Lr)@mu-coef@shifts
    tt=np.array(tt); cc=np.array(cc).T
    V=np.vstack([tt[:,:128],rows])
    d=np.r_[tt[:,128],shifts]
    Cout=np.column_stack([cc,coef])
    assert V.shape==(84,128) and Cout.shape==(12,84)
    np.savez(f"/work/{name}.npz",V=V,d=d,C=Cout,e=outbias)
    report=dict(name=name,rank=r,inactive=inactive,
                pairs=[[int(ids[keep[p]]),int(ids[keep[q]])] for p,q in pairs],
                geometry_score=float(np.sqrt(sum(data[pq][0] for pq in pairs)+np.sum(sv[r:]**2)/12)),
                affine_residual=float(np.linalg.norm(sv[r:])/np.sqrt(12)))
    reports.append(report); print(report)
Path("/work/candidate_designs.json").write_text(json.dumps(reports,indent=2))
# Select the default by the previously defined weight-only score.
base=min(reports[:3],key=lambda z:z["geometry_score"])["name"]
Path("/work/answer.npz").write_bytes(Path(f"/work/{base}.npz").read_bytes())
print("Weight-only default:",base)
# Prepare predetermined validation batches; these are copied, never evaluated here.
order=np.random.default_rng(1707).permutation(len(s["calibration"]))
np.save("/work/validation_order.npy",order)
for j in range(64):
    np.save(f"/work/batch8_{j:02d}.npy",s["calibration"][order[8*j:8*j+8]])
for j in range(32):
    np.save(f"/work/batch3_{j:02d}.npy",s["calibration"][order[3*j:3*j+3]])
