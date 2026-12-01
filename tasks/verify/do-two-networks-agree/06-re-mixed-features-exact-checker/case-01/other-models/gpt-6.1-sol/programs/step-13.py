# WHY: Globally maximize each second-layer activation difference with finitely many whole-box LPs, not pointwise network runs.
import numpy as np,pickle,time,itertools
from scipy.optimize import linprog
from scipy import sparse
C=np.load("/work/answer.npz"); D=np.load("/work/weights_copy.npz")
with open("/work/symbolic.pkl","rb") as f:S=pickle.load(f)
with open("/work/peak_lps.pkl","rb") as f:P=pickle.load(f)
I1,I2=S["info"][:2]
E=np.array(I1["defs"],dtype=float); m=len(E)
base=sparse.hstack([sparse.csr_matrix(E[:,1:17]),-sparse.eye(m),sparse.csr_matrix((m,1))],format="csr")
bb=-E[:,0]
varbounds=[(-1,1)]*16+[(0,None)]*(m+1)
objective=np.r_[np.zeros(16+m),-1.]
a_by_group={r["group"]:r for r in P["results"]["A"]}
b_by_group={r["group"]:r for r in P["results"]["B"]}
alignment=np.load("/work/layer2_align.npz")["matches"]
gains={}
for n,p in [("A","a"),("B","b")]:
    w4=D[n+"_W4"].copy()
    w4[0,C[p+"_kind"][2]==0]=0
    c2=(w4@D[n+"_W3"])[0]
    gg={}
    for r in P["results"][n]:
        g=r["group"]; ref=I2["Z"][n][r["unit"]]
        normref=r["normalization"]
        total=0.
        for i in range(256):
            if C[p+"_kind"][1,i]==2 and int(C[p+"_group"][1,i])==g:
                ratio=C[p+"_scale"][1,i]/C[p+"_scale"][1,r["unit"]]
                total+=c2[i]*ratio*normref
        gg[g]=total
    gains[n]=gg
print("Third-layer affine-path gains for first 12 peak pairs:",
      [(int(a[1]),gains["A"][int(a[1])],gains["B"][int(a[2])]) for a in alignment[:12]])
answers=[]; t0=time.time(); count=0
for match in alignment:
    _,ga,gb,ia,ib,p2=match
    ga,gb,ia,ib=map(int,[ga,gb,ia,ib])
    ra=a_by_group[ga]; rb=b_by_group[gb]
    qa=np.array(I2["Z"]["A"][ia],dtype=float)/2**I2["shift"]/ra["normalization"]
    qb=np.array(I2["Z"]["B"][ib],dtype=float)/2**I2["shift"]/p2/ra["normalization"]
    delta=qa-qb
    assert np.all(delta[:17]==0) and np.all(delta[17:]>=0)
    support=np.flatnonzero(delta[17:]>0)
    best=None
    peak_constraint=sparse.csr_matrix(np.r_[np.zeros(16),-qa[17:],1.][None,:])
    for mask in range(1,2**len(support)):
        subset=[support[j] for j in range(len(support)) if mask>>j&1]
        affine_delta=np.sum(delta[17+np.array(subset),None]*E[subset],axis=0)
        d_constraint=sparse.csr_matrix(np.r_[-affine_delta[1:17],np.zeros(m),1.][None,:])
        res=linprog(objective,A_ub=sparse.vstack([base,peak_constraint,d_constraint],format="csr"),
                    b_ub=np.r_[bb,qa[0],affine_delta[0]],bounds=varbounds,method="highs")
        count+=1
        if res.success and (best is None or -res.fun>best["maximum"]):
            best=dict(maximum=-res.fun,point=res.x[:16].copy(),group=ga,bgroup=gb,
                      unit=ia,bunit=ib,gain=gains["A"][ga],bgain=gains["B"][gb])
    if best is None:raise RuntimeError(("no LP witness",ga))
    answers.append(best)
answers.sort(key=lambda r: r["maximum"]*max(abs(r["gain"]),abs(r["bgain"])),reverse=True)
print("LP count",count,"elapsed",time.time()-t0)
print("Top 16 weighted feature bounds",
      [(r["group"],r["maximum"],r["gain"],r["bgain"],
        r["maximum"]*max(abs(r["gain"]),abs(r["bgain"]))) for r in answers[:16]])
print("Feature maximum quantiles",np.quantile([r["maximum"] for r in answers],[0,.5,.9,1]))
with open("/work/difference_lps.pkl","wb") as f:pickle.dump(answers,f)
np.save("/work/lp_difference_candidates.npy",np.array([r["point"] for r in answers[:8]]))
