# WHY: Factor weight differences using recovered initial head matrices, with held-out weight coefficients for validation.
import numpy as np, json
from pathlib import Path
from scipy.linalg import null_space
from scipy.optimize import minimize
seed=int(np.load("/work/recovered_seed.npy")[0,0])
raw=np.random.RandomState(seed).randint(0,2**32,330000,dtype=np.uint32)
u=(raw&0xffffff).astype(float)/2**24-.5
off=309440
B=u[off:off+16384].reshape(128,128)
H=u[off+16512:off+16512+1280].reshape(10,128)
Q=null_space(np.ones((1,10)))
A=Q.T@H
z=np.load("/work/initialization_subtracted.npz")
records=json.loads(Path("/work/pair_structure_scores.json").read_text())
saved={}; all_sims=[]
def optimize_factor(A,B,D,lam=.003):
    C=D@D.T
    denom=np.trace(C)
    def objective(g):
        F=(A*g[None,:])@B
        K=F@F.T+1e-10*np.eye(9)
        Ki=np.linalg.inv(K)
        L=F@C@F.T
        score=np.trace(Ki@L)
        derivative=2*(Ki@F@C-Ki@L@Ki@F)
        grad=-np.sum((derivative@B.T)*A,axis=0)/denom
        grad+=2*lam*(g-.5)/len(g)
        return -score/denom+lam*np.mean((g-.5)**2),grad
    opt=minimize(objective,np.full(128,.5),jac=True,method="L-BFGS-B",
                 bounds=[(.02,1.)]*128,options={"maxiter":400,"ftol":1e-11,"gtol":1e-7})
    return opt.x,opt
def explained(F,D):
    decoded=np.linalg.lstsq(F.T,D,rcond=1e-9)[0]
    return float(np.linalg.norm(F.T@decoded)**2/np.linalg.norm(D)**2)
for power in (0,1):
    d=z["update6"]/z["scale6"][:,None,None,None]**power
    D=d.reshape(128,128,7)
    train=D[:,:,::2].reshape(128,-1)
    valid=D[:,:,1::2].reshape(128,-1)
    g,opt=optimize_factor(A,B,train)
    F0=A@B;F=(A*g[None,:])@B
    print("Power",power,"optimization success",opt.success,
          "initial train/heldout",explained(F0,train),explained(F0,valid),
          "factorized train/heldout",explained(F,train),explained(F,valid),
          "factor quantiles",np.round(np.quantile(g,[0,.25,.5,.75,1]),3))
    # The resulting class directions and prototypes are algebraic functions of weights only.
    m=Q@np.linalg.lstsq(F.T,D.reshape(128,-1),rcond=1e-9)[0]
    m=m.reshape(10,128,7)
    saved[f"factor{power}"]=g
    saved[f"prototype{power}"]=m
    for mode in ("flat","mean"):
        v=m.reshape(10,-1) if mode=="flat" else m.mean(2)
        v-=v.mean(0,keepdims=True)
        n=np.linalg.norm(v,axis=1)
        sim=(v@v.T)/(n[:,None]*n[None,:])
        all_sims.append(sim)
        ranking=sorted([(float(np.mean([sim[a,b] for a,b in r["full_class_pairs"]])),
                         r["absent"]) for r in records],reverse=True)
        print("Pair ranking",power,mode,ranking[:8])
sim=np.mean(all_sims,axis=0)
print("Factorized mean class similarity:\n",np.round(sim,3))
new=[]
for r in records:
    rr=dict(r)
    rr["factorized_score"]=float(np.mean([sim[a,b] for a,b in r["full_class_pairs"]]))
    new.append(rr)
new.sort(key=lambda x:x["factorized_score"],reverse=True)
print("Combined factorized top hypotheses:")
for r in new[:12]:print(r["absent"],r["factorized_score"],r["full_class_pairs"])
Path("/work/factorized_pair_scores.json").write_text(json.dumps(new))
np.savez("/work/factorized_class_directions.npz",similarity=sim,**saved)
s=np.zeros(14,dtype=np.float64);s[[1,5,9,10]]=1.
np.savez("/work/answer.npz",s=s)
