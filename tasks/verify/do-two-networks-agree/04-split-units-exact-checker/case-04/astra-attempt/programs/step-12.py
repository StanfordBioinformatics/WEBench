# WHY: Optimize pairwise ReLU discrepancies over full-domain activation regions, returning LP witnesses.
import numpy as np, pickle, itertools, time
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, hstack, vstack
with open("/work/algebra_state.pkl","rb") as f: st=pickle.load(f)
with open("/work/exact_alignment.pkl","rb") as f: al=pickle.load(f)
E1=np.array(st["history"][0]["canonical"],dtype=float)
E2=np.array(st["history"][1]["canonical"],dtype=float)
n=len(E1); nv=16+n+1
base=np.zeros((n,nv))
base[:,:16]=E1[:,1:]
base[:,16:16+n]=-np.eye(n)
baseb=-E1[:,0]
bounds0=[(-1.,1.)]*16+[(0.,float(u)) for u in st["history"][0]["upper"]]+[(0.,None)]
c=np.zeros(nv);c[-1]=-1
results=[];calls=0;t0=time.time()
for a,d in al["deltas"].items():
    inds=np.flatnonzero(d)
    extra=np.zeros((2,nv))
    extra[0,16:16+n]=-E2[a,17:];extra[0,-1]=1
    extra[1,16:16+n]=-d;extra[1,-1]=1
    Aub=csr_matrix(np.vstack([base,extra]))
    bub=np.r_[baseb,E2[a,0],0.]
    best=None
    for mask in itertools.product((0,1),repeat=len(inds)):
        bounds=list(bounds0)
        eq=[];beq=[]
        for j,on in zip(inds,mask):
            if on:
                row=np.zeros(nv)
                row[:16]=-E1[j,1:]
                row[16+j]=1
                eq.append(row);beq.append(E1[j,0])
            else:
                bounds[16+j]=(0.,0.)
        r=linprog(c,A_ub=Aub,b_ub=bub,
                  A_eq=csr_matrix(np.array(eq)) if eq else None,
                  b_eq=np.array(beq) if eq else None,
                  bounds=bounds,method="highs")
        calls+=1
        if r.success and (best is None or -r.fun>best["peak"]):
            best=dict(a=int(a),b=al["pairs"][a],peak=float(-r.fun),x=r.x[:16].copy(),mask=mask)
    if best is not None:
        best["score"]=best["peak"]*abs(al["sens"][a])
        best["lipscore"]=best["peak"]*al["lip"][a]
        results.append(best)
print("LP calls",calls,"seconds",time.time()-t0)
print("Maximum pair discrepancies quantiles",np.quantile([r["peak"] for r in results],[0,.5,.9,1]))
print("Top weight-path scores",[(r["a"],r["peak"],r["score"]) for r in sorted(results,key=lambda r:r["score"],reverse=True)[:20]])
with open("/work/pair_lp.pkl","wb") as f: pickle.dump(results,f)
selected=sorted(results,key=lambda r:r["score"],reverse=True)[:8]
np.save("/work/pair_witnesses.npy",np.array([r["x"] for r in selected]))
print("Prepared witness groups",[r["a"] for r in selected])
