# WHY: Generate a fixed, weight-only pool of box witnesses from convex activation regions, without network evaluation.
import numpy as np, pickle
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic.pkl","rb"))
T=pickle.load(open("/work/pairs.pkl","rb"))
E1=np.array(S["layers"][0]["es"],dtype=float)
E2=np.array(S["layers"][1]["es"],dtype=float)
n1=len(E1)
A=np.c_[E1[:,1:],-np.eye(n1)]
b=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*n1
ka=[p[0] for p in T["pairs"]]
rng=np.random.default_rng(32017)
vertices=[]
for j in range(64):
    caps=ka if j<32 else [ka[(j-32)*3 % len(ka)]]
    eg=E2[caps]
    AA=np.r_[A,-eg[:,1:]]
    bb=np.r_[b,eg[:,0]]
    c=np.r_[rng.normal(size=16),np.zeros(n1)]
    r=linprog(c,A_ub=AA,b_ub=bb,bounds=bounds,method="highs")
    assert r.success,r.message
    vertices.append(r.x[:16])
V=np.array(vertices)
Q=np.r_[V,.5*V[:32],.75*V[32:]]
Q=np.clip(Q,-1,1).astype(np.float64)
np.save("/work/fixed_region_pool.npy",Q)
for j in range(16):
    np.save(f"/work/region_batch_{j:02d}.npy",Q[8*j:8*j+8])
print("Saved fixed pool:",Q.shape,"maximum absolute coordinate",np.max(abs(Q)))
print("Pool batch files: /work/region_batch_00.npy through /work/region_batch_15.npy")
