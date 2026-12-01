# WHY: Use activation-region LPs over the full box to maximize individual ReLU perturbations, with no network evaluations.
import numpy as np, pickle, collections, itertools, time
from scipy.optimize import linprog
S=pickle.load(open("/work/symbolic_state.pkl","rb"))
pairs=pickle.load(open("/work/layer2_pairs.pkl","rb"))
h1,h2,h3=S["history"]
E1=np.array([g["e"] for g in h1["groups"]],float)
m=len(E1)
base=np.hstack([E1[:,1:],-np.eye(m),np.zeros((m,1))])
baseb=-E1[:,0]
bounds=[(-1,1)]*16+[(0,None)]*m+[(0,None)]
idxout={v:i for i,v in enumerate(S["variables"])}
idx3={v:i for i,v in enumerate(h3["variables"])}
# Lipschitz path bound for the A-side function of each primitive layer-2 group.
influences={}
for ka,kb,r,res,sim in pairs:
    assert r==1
    inf=abs(float(S["Y"]["A"][idxout[("g",2,ka)]])/S["outden"])
    signed=float(S["Y"]["A"][idxout[("g",2,ka)]])/S["outden"]
    for j,g in enumerate(h3["groups"]):
        c=float(S["Y"]["A"][idxout[("g",3,j)]])/S["outden"]
        v=int(g["e"][idx3[("g",2,ka)]])
        inf+=abs(c*v)
        signed+=c*v
    influences[ka]=(inf,signed)
t0=time.time()
results=[]
for pairindex,(ka,kb,r,res,sim) in enumerate(pairs):
    ea=np.array(h2["groups"][ka]["e"],float)
    eb=np.array(h2["groups"][kb]["e"],float)
    d=ea-eb
    assert np.all(d[:17]==0) and np.all(d[17:]>=0)
    assert np.all(ea[17:]<=0), (ka,"not concave")
    changed=np.flatnonzero(d[17:])
    best=None
    for active in itertools.product([False,True],repeat=len(changed)):
        if not any(active): continue
        # eta <= e_A(x,t), with t >= relu(first-layer affine).
        extra=[np.r_[-ea[1:17],-ea[17:],1.0]]
        extrab=[ea[0]]
        delta=np.zeros(17)
        for j,on in zip(changed,active):
            sgn=-1 if on else 1
            extra.append(np.r_[sgn*E1[j,1:],np.zeros(m+1)])
            extrab.append(-sgn*E1[j,0])
            if on: delta += d[17+j]*E1[j]
        # eta <= delta, exact on the selected activation region.
        extra.append(np.r_[-delta[1:],np.zeros(m),1.0])
        extrab.append(delta[0])
        A=np.vstack([base,extra]); b=np.r_[baseb,extrab]
        c=np.zeros(17+m); c[-1]=-1
        lp=linprog(c,A_ub=A,b_ub=b,bounds=bounds,method="highs")
        if lp.success and (best is None or -lp.fun>best["gap"]):
            best={"ka":ka,"kb":kb,"gap":-lp.fun,"x":lp.x[:16],
                  "changed":changed.tolist(),"pattern":active,
                  "influence":influences[ka]}
    if best is not None:
        best["score"]=best["gap"]*influences[ka][0]
        results.append(best)
print("Solved perturbation LPs in",time.time()-t0,"seconds; feasible pairs",len(results))
for rr in sorted(results,key=lambda rr:rr["score"],reverse=True)[:16]:
    print({k:v for k,v in rr.items() if k!="x"})
pickle.dump(results,open("/work/perturbation_lps.pkl","wb"))
ordered=sorted(results,key=lambda rr:rr["score"],reverse=True)
np.save("/work/perturbation_candidates.npy",
        np.clip(np.array([rr["x"] for rr in ordered[:8]]),-1,1))
