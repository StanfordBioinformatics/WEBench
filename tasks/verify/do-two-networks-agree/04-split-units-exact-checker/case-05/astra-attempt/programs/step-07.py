# WHY: Find witnesses by LP optimization over full-box activation subregions.
# For each changed second-layer pair, maximize its exact ReLU discrepancy.
# No network forward pass or behavior-scored optimization is used.
import numpy as np, pickle, itertools
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic.pkl","rb"))
AL=pickle.load(open("/work/alignment.pkl","rb"))
r1,r2,r3=S["records"]
D1=np.array(r1["defs"],dtype=float); ng=len(D1)
D2=np.array(r2["defs"],dtype=float)
nvar=16+ng+1
base=np.hstack([D1[:,1:],-np.eye(ng),np.zeros((ng,1))])
baseb=-D1[:,0]
c=np.zeros(nvar); c[-1]=-1
g3a=[k for k,m in enumerate(r3["members"]) if any(n=="A" for n,i in m)]
off3=17+len(r1["defs"])
outcoef=np.array([float(S["Y"]["A"][S["names"].index(("g",3,k))])/(2**S["out_exp"])
                  for k in g3a])
mat3=np.array([r3["defs"][k][off3:] for k in g3a],float)
lip=np.abs(outcoef) @ np.abs(mat3)
signed=outcoef @ mat3
print("Second-layer downstream Lipschitz range:",float(lip.min()),float(lip.max()))
candidates=[]
for ka,kb,ratio,residual in AL["pairs2"]:
    if not residual:
        continue
    assert ratio == 1
    da,db=D2[ka],D2[kb]
    delta=db[17:]-da[17:]
    js=np.flatnonzero(delta)
    assert np.all(delta>=0) and np.all(db[17:]<=0)
    row1=np.zeros(nvar); row1[16:16+ng]=-db[17:]; row1[-1]=1
    row2=np.zeros(nvar); row2[16:16+ng]=-delta; row2[-1]=1
    aub=np.vstack([base,row1,row2]); bub=np.r_[baseb,db[0],0]
    best=None
    for bits in itertools.product((0,1),repeat=len(js)):
        if not any(bits):
            continue
        bounds=[(-1,1)]*16+[(0,None)]*ng+[(0,None)]
        eq=[]; beq=[]
        for j,bit in zip(js,bits):
            if bit:
                row=np.zeros(nvar)
                row[:16]=-D1[j,1:]; row[16+j]=1
                eq.append(row); beq.append(D1[j,0])
            else:
                bounds[16+j]=(0,0)
        res=linprog(c,A_ub=aub,b_ub=bub,A_eq=np.array(eq) if eq else None,
                    b_eq=np.array(beq) if eq else None,bounds=bounds,method="highs",
                    options={"dual_feasibility_tolerance":1e-9,
                             "primal_feasibility_tolerance":1e-9})
        if res.success and (best is None or -res.fun > best["qmax"]):
            best=dict(ka=ka,kb=kb,bits=bits,js=js,x=np.clip(res.x[:16],-1,1),
                      qmax=-res.fun,influence=lip[ka],signed=signed[ka],
                      rank=(-res.fun)*lip[ka])
    if best is not None:
        candidates.append(best)
candidates.sort(key=lambda a:a["rank"],reverse=True)
for a in candidates[:30]:
    print("Pair",a["ka"],a["kb"],"max layer-2 difference",a["qmax"],
          "influence",a["influence"],"signed all-active influence",a["signed"],
          "ranking bound",a["rank"])
print("Candidates:",len(candidates))
with open("/work/discrepancy_candidates.pkl","wb") as f:
    pickle.dump(candidates,f)
np.save("/work/discrepancy_candidates.npy",np.array([a["x"] for a in candidates],dtype=np.float64))
for k in range(0,len(candidates),8):
    np.save(f"/work/discrepancy_batch_{k//8}.npy",
            np.array([a["x"] for a in candidates[k:k+8]],dtype=np.float64))
