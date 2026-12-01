# WHY: Search only the fixed algebraic weight-tensor objective from alternative
# factorizations. Selection uses no examples, activations, or network outputs.
import numpy as np, sys, time, json
from scipy.optimize import minimize
from scipy.special import ndtr
sys.path.insert(0,"/work")
from tensor_objective import TensorObjective
d=dict(np.load("/work/joint_tensor_data.npz"))
obj=TensorObjective(d)
bestx=np.load("/work/joint_tensor_opt.npy")
bestval=obj(bestx)[0]
Cbase,Ubase,tbase,_,_=obj.unpack(bestx)
rng=np.random.default_rng(941)
records=[]
start=time.time()
for run in range(8):
    if run<5:
        R=np.linalg.qr(rng.normal(size=(12,12)))[0]
        Ur=R@Ubase
        lens=np.linalg.norm(Ur,axis=1)
        U0=Ur/lens[:,None]
        C0=(Cbase@R.T)*lens[None,:]
        t0=rng.uniform(.3,1.3,12)
    else:
        # Spherical clustering of incoming weight directions, weighted by
        # outgoing matrix-column norms, followed by a weight-matrix solve.
        S=d["S"]
        importance=np.linalg.norm(d["Hs"]@d["F"]*d["ga"][None,:],axis=0)**2
        sel=[rng.choice(128,p=importance/importance.sum())]
        while len(sel)<12:
            dist=np.min(2-2*S@S[sel].T,axis=1).clip(0)
            probs=importance*dist
            sel.append(rng.choice(128,p=probs/probs.sum()))
        U0=S[sel].copy()
        for it in range(40):
            group=np.argmax(S@U0.T,axis=1)
            for j in range(12):
                rows=(group==j)
                if np.any(rows):
                    u=np.sum(importance[rows,None]*S[rows],axis=0)
                    U0[j]=u/np.linalg.norm(u)
        C0=(d["M"]@d["J"]@U0.T)@np.linalg.inv(U0@d["J"]@U0.T+.001*np.eye(12))
        t0=np.full(12,-.2)
    x0=obj.pack(C0,U0,t0)
    opt=minimize(obj,x0,jac=True,method="L-BFGS-B",
                 bounds=[(None,None)]*3072+[(-.75,4.)]*12,
                 options={"maxiter":800,"maxcor":20,"ftol":2e-10,"gtol":3e-6})
    details=obj(opt.x,details=True)
    rec={"run":run,"value":float(opt.fun),"iterations":int(opt.nit),
         "linear":float(details["linear"]),"terms":details["terms"].tolist()}
    records.append(rec)
    np.save(f"/work/joint_restart_{run}.npy",opt.x)
    if opt.fun<bestval:
        bestval=opt.fun;bestx=opt.x.copy()
    print(rec,"elapsed",round(time.time()-start,1),flush=True)
np.save("/work/joint_tensor_best.npy",bestx)
with open("/work/tensor_restarts.json","w") as f:json.dump(records,f)
C,U,t,_,_=obj.unpack(bestx)
P=U@d["Si"];B=d["Hi"]@C;mix=P/d["ga"][None,:]
qnew=ndtr(t);pnew=np.exp(-t*t/2)/np.sqrt(2*np.pi)
fcw=B/qnew[None,:]
np.savez("/work/joint_best12.npz",
         conv6_w=(mix@d["A"]).reshape(12,128,7,1).astype(np.float64),
         conv6_b=(mix@(d["b"]-d["be"])+t).astype(np.float64),
         fc1_w=fcw.astype(np.float64),
         fc1_b=(d["fc1_b"]+d["F"]@(d["ga"]*d["phi"]+d["be"]*d["q"])
                -fcw@(pnew+t*qnew)).astype(np.float64))
print("best",obj(bestx,details=True))
print("best offsets",t)
