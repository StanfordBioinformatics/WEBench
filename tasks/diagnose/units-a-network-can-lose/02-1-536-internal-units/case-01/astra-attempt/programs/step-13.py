# WHY: Exclude remaining removal candidates using additional full activation-cell LP certificates and exact coefficient identities.
import sys,numpy as np,time
from scipy.optimize import linprog
sys.path.insert(0,"/work")
from greedy_region import greedy_region
from region_checks import analyze
w=np.load("/work/source_weights.npz");c=np.load("/work/canonical.npz")
state=dict(np.load("/work/candidate_state.npz"))
start=time.time()
for seed in range(2,10):
    score=state["mixed"].sum(axis=1)+state["fp"][:768,:].sum(axis=1)+state["fp"][:,:768].sum(axis=0)
    choices=np.argsort(-score,kind="stable")
    requirements=[]; C=[];rhs=[]
    for i in choices:
        if score[i]==0 or len(requirements)>=4:break
        g=int(c["inds"][i]);b=int(c["scale"][i]>0)
        if any(gg==g for gg,bb in requirements):continue
        s=2*b-1;r=c["R"][g]
        test=linprog(np.zeros(12),A_ub=np.array(C+[-s*r[:12]]),
                     b_ub=np.array(rhs+[s*r[-1]-0.01]),
                     bounds=list(zip(w["lo"],w["hi"])),method="highs")
        if test.success:
            requirements.append((g,b));C.append(-s*r[:12]);rhs.append(s*r[-1]-0.01)
    print("seed",seed,"requirements",requirements,flush=True)
    reg=greedy_region(w,c,seed,requirements)
    if reg is None:continue
    np.savez(f"/work/region_g{seed}.npz",**reg)
    state=analyze(w,c,reg,state)
    np.savez("/work/candidate_state.npz",**state)
print("seconds",time.time()-start)
print("first pairs",np.argwhere(state["fp"])[:100].tolist(),"total",int(state["fp"].sum()))
print("first still mixed",np.where(np.any(state["mixed"],axis=1))[0].tolist())
print("second never positive",np.where(~state["positive"])[0].tolist())
