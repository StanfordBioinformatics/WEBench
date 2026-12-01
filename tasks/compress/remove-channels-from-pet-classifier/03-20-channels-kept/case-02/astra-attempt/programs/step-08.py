# WHY: Build a balanced metric entirely from supplied weight products, then solve the same finite weight-tensor factorization in that metric.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"; os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
old=dict(np.load("/work/tensor_setup.npz"))
adj=np.load("/work/adjacent_metrics.npz")
Rnew=.5*old["R"]+.5*adj["both"]
ev,Q=np.linalg.eigh(Rnew)
Unew=(Q*np.sqrt(np.maximum(ev,1e-12)))@Q.T
F=old["F"]; c=old["coef"][0]
Z=F*c[None,:]
Ei=np.sum((Z.T@Z)*Rnew)
Zm=old["L"]@Z
Em=np.sum((Zm.T@Zm)*Rnew)
Mnew=np.eye(128)+(Ei/Em)*old["M"]
Mnew=Mnew/(np.trace(Mnew)/128)
em,qm=np.linalg.eigh(Mnew)
Lnew=(qm*np.sqrt(np.maximum(em,1e-12)))@qm.T
new=old.copy(); new.update(R=Rnew,U=Unew,L=Lnew,M=Mnew)
np.savez("/work/balanced_setup.npz",**new)
print("Unweighted/classifier first-tensor energies",Ei,Em,
      "classifier metric multiplier",Ei/Em,flush=True)
code=open("/work/fit_offsets.py").read()
code=code.replace('/work/tensor_setup.npz','/work/balanced_setup.npz')
code=code.replace('[(-1.0,2.5)]*20','[(-1.0,4.0)]*20')
open("/work/fit_balanced.py","w").write(code)
exec(code)
prior=np.load("/work/offset_best.npz")
Pold=np.linalg.solve(old["U"].T,prior["V"].T).T
Vinit=Pold@Unew
norm=np.linalg.norm(Vinit,axis=1)
Vinit=Vinit/norm[:,None]
starts=[("prior",np.r_[Vinit.ravel(),prior["t"]/norm])]
starts += [(str(seed),initialization(seed)) for seed in [17,31,43,59,71,89,103,127,149,163,179]]
best=None
for tag,x0 in starts:
    rr=minimize(calc,x0,jac=True,bounds=bounds,method="L-BFGS-B",
        options={"maxiter":1800,"ftol":1e-12,"gtol":1e-6,"maxls":30,"maxcor":25})
    loss,V,B,t,mut,losses=calc(rr.x,True)
    print(tag,"iters",rr.nit,"objective",loss,
          "degree1/2/rest",np.round([losses[0],losses[1],losses[2:].sum()],5),
          "offset range",np.round([t.min(),np.median(t),t.max()],3),flush=True)
    np.savez(f"/work/balanced_fit_{tag}.npz",V=V,B=B,t=t,mut=mut,loss=loss,losses=losses)
    if best is None or loss<best[0]:
        best=(loss,tag)
        np.savez("/work/balanced_best.npz",V=V,B=B,t=t,mut=mut,loss=loss,losses=losses)
print("Best by balanced weight objective",best,"source normsq",const)
