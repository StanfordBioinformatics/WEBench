# WHY: Test spectral reconstructions of class-index weight directions and compare independent weight-only rankings.
import numpy as np, json
from pathlib import Path
from scipy.linalg import null_space
z=np.load("/work/initialization_subtracted.npz")
d0=np.load("/work/class_weight_directions.npz")
fac=np.load("/work/factorized_class_directions.npz")
records=json.loads(Path("/work/pair_structure_scores.json").read_text())
seed=int(np.load("/work/recovered_seed.npy")[0,0])
raw=np.random.RandomState(seed).randint(0,2**32,330000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/2**24-.5
B=u[309440:309440+16384].reshape(128,128)
H=u[309440+16512:309440+16512+1280].reshape(10,128)
Q=null_space(np.ones((1,10)))
A=Q.T@H
sims=[]
for power in (0,1):
    D=(z["update6"]/z["scale6"][:,None,None,None]**power).reshape(128,-1)
    U,S,Vt=np.linalg.svd(D,full_matrices=False)
    print("Power",power,"weight-change energy in top 3,9,16,32 directions:",
          np.round([np.sum(S[:r]**2)/np.sum(S**2) for r in (3,9,16,32)],3))
    for gated in (False,True):
        F=A@B if not gated else (A*fac[f"factor{power}"][None,:])@B
        for rank in (9,16,32):
            T=F@U[:,:rank]
            p,sv,vt=np.linalg.svd(T,full_matrices=False)
            rotation=p@vt
            M=Q@rotation@(S[:rank,None]*Vt[:rank])
            M=M.reshape(10,128,7)
            v=M.reshape(10,-1)
            n=np.linalg.norm(v,axis=1)
            sim=(v@v.T)/(n[:,None]*n[None,:])
            sims.append(sim)
            ranked=sorted([(float(np.mean([sim[a,b] for a,b in r["full_class_pairs"]])),
                            r["absent"]) for r in records],reverse=True)
            print("Spectral variant",power,gated,rank,"top",ranked[:4])
sim=np.mean(sims,axis=0)
print("Mean spectral similarity:\n",np.round(sim,3))
out=[]
for r in records:
    rr=dict(r)
    rr["spectral_score"]=float(np.mean([sim[a,b] for a,b in r["full_class_pairs"]]))
    out.append(rr)
out.sort(key=lambda r:r["spectral_score"],reverse=True)
print("Mean spectral top:",[(r["absent"],round(r["spectral_score"],4)) for r in out[:12]])
Path("/work/spectral_pair_scores.json").write_text(json.dumps(out))
np.save("/work/spectral_similarity.npy",sim)

parents=json.loads(Path("/work/pcg_parent_search.json").read_text())["records"]
factor_scores={tuple(r["absent"]):r["factorized_score"] for r in
               json.loads(Path("/work/factorized_pair_scores.json").read_text())}
spectral_scores={tuple(r["absent"]):r["spectral_score"] for r in out}
seen=set();summary=[]
for r in parents:
    key=(r["root"],tuple(r["absent"]),r["scenario"])
    if key in seen:continue
    seen.add(key)
    avg=(r["pair_score"]+factor_scores[tuple(r["absent"])]+spectral_scores[tuple(r["absent"])])/3
    summary.append((avg,r["root"],r["absent"],r["scenario"],r["low"],r["high"]))
print("Parent candidates by combined weight-only agreement:")
for row in sorted(summary,reverse=True)[:10]:print(row)
