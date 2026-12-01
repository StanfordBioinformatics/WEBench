# WHY: Validate locally varying update-trace coefficients, with all objectives restricted to weight tensors.
import numpy as np
B=W["W2"];K=np.setdiff1d(np.arange(16),W["lost_units"].astype(int))
act=K[np.linalg.norm(B[K],axis=1)>1]
ff=np.load("/work/init_trace_features.npz")
core=["base","gains","upgram","downgram"]
sel=np.isin(ff["groups"],core);X=ff["X"][:,:,sel];p=X.shape[2]
ups=np.load("/work/refined_upstream_kernels.npz")
hfile=np.load("/work/downstream_kernels.npz")
H=hfile["H"][np.flatnonzero(hfile["names"]=="('dD', 40, 'adapt_half', 0)")[0]]
S=np.load("/work/upstream_smoother.npz")["S"]
mom=np.load("/work/moment_corrected_cv.npz");F=mom["F"];desired=mom["desired"]
dual=np.linalg.solve(F.T@F,F.T)
F6=np.load("/work/repair_features.npz")["F"];F6=F6/np.linalg.norm(F6,axis=0)
results=[];preds=[];configs=[];gates_save=[]
for gn in ["end1","both4"]:
    G=ups["G"][np.flatnonzero(ups["names"]==gn)[0]]
    s,u=np.linalg.eigh(G)
    q,_=np.linalg.qr(np.c_[np.ones(320),u[:,::-1][:,:8]])
    gates=q*np.sqrt(320)
    gates_save.append(gates)
    for ng in [2,4,8]:
        XX=np.einsum("kir,ig->kirg",X,gates[:,:ng]).reshape(16,320,p*ng)
        for localreg in [300,1000,3000,10000,30000]:
            penalty=np.tile(np.r_[100,np.full(ng-1,localreg)],p)
            P=[];Pcond=[]
            for j in act:
                k=act[act!=j];xt=XX[k].reshape(-1,p*ng)
                co=np.linalg.solve(xt.T@xt+np.diag(penalty),xt.T@B[k].ravel())
                pp=np.einsum("kif,f->ki",XX,co);P.append(pp[j])
                cf=np.linalg.solve(H[np.ix_(k,k)]+.03*np.eye(len(k)),H[k,j])
                Pcond.append(pp[j]+cf@(B[k]-pp[k])@S)
            for cond,pp in [(False,np.array(P)),(True,np.array(Pcond))]:
                for moment in [False,True]:
                    Pout=pp.copy()
                    if moment:Pout+=(desired-Pout@F)@dual
                    E=Pout-B[act]
                    sc=(np.sum(E*E)/np.sum(B[act]**2),np.sum((E@F6)**2)/np.sum((B[act]@F6)**2))
                    results.append((*sc,gn,ng,localreg,cond,moment));preds.append(Pout)
                    configs.append((gn,ng,localreg,cond,moment))
print("best raw",sorted(results)[:12])
print("best balanced",sorted(results,key=lambda x:x[0]+x[1])[:12])
np.savez("/work/local_trace_cv.npz",preds=np.array(preds),scores=np.array([r[:2] for r in results]),
         configs=np.array(configs,dtype=str),act=act)
np.savez("/work/local_trace_gates.npz",gates=np.array(gates_save),names=np.array(["end1","both4"]))
