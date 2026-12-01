# WHY: Search additional initializations of the same fixed weight-tensor objective; no behavioral measurements are used.
import sys, numpy as np
sys.path.insert(0,"/work")
from robust_factor import RobustTensorFactor
fac=RobustTensorFactor()
sel=np.load("/work/robust_selection.npz")
records=list(map(tuple,sel["records"]))
best_seed=int(sel["best_seed"])
best_x=np.load(f"/work/robust_factor{best_seed}.npz")["x"]
best_loss=float(fac.evaluate(best_x)[0])
rng=np.random.default_rng(6831)
for seed in range(16,64):
    if seed<48:
        x0=fac.initial(seed)
    else:
        x0=best_x.copy()
        V,t,r=fac.unpack(x0)
        Z=V+rng.normal(scale=.035,size=V.shape)
        Z/=np.linalg.norm(Z,axis=1,keepdims=True)
        x0=np.r_[Z.ravel(),np.clip(t+rng.normal(scale=.10,size=20),-1.5,3.)]
    res=fac.optimize_from(x0,maxiter=1400)
    records.append((seed,float(res.fun),int(res.nit)))
    np.savez(f"/work/robust_factor{seed}.npz",x=res.x,loss=res.fun)
    if res.fun<best_loss:
        best_loss=float(res.fun); best_seed=seed; best_x=res.x.copy()
        fac.save(best_x,"/work/answer.npz")
        print("new lowest weight objective",seed,best_loss,"iterations",res.nit)
    elif seed%8==7:
        print("completed seed",seed,"objective",float(res.fun),"best",best_loss)
np.savez("/work/robust_selection.npz",records=np.array(records),best_seed=best_seed)
report=fac.save(best_x,"/work/answer.npz")
print("FINAL WEIGHT-ONLY SELECTION",best_seed,best_loss)
print("linear and second tensor relative residuals",report["relative_tensor_residuals"][:2])
print("tensor trace squared errors",fac.last_term_errors[6:])
print("thresholds",report["thresholds"])
