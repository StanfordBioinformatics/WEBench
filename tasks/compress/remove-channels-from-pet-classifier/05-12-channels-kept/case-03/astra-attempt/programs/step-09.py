# WHY: Optimize the verified weight-only tensor decomposition and convert the
# resulting factors analytically into the four submission arrays.
import numpy as np, sys, time
from scipy.optimize import minimize
from scipy.special import ndtr
sys.path.insert(0,"/work")
from tensor_objective import TensorObjective
d=dict(np.load("/work/joint_tensor_data.npz"))
obj=TensorObjective(d)
x0=np.load("/work/joint_tensor_initial.npy")
start=time.time(); count=[0]
def callback(x):
    count[0]+=1
    if count[0]%100==0:
        print("iteration",count[0],"seconds",round(time.time()-start,1),obj(x,details=True),flush=True)
opt=minimize(obj,x0,jac=True,method="L-BFGS-B",
             bounds=[(None,None)]*3072+[(-0.75,4.)]*12,
             callback=callback,
             options={"maxiter":900,"maxcor":20,"ftol":1e-11,"gtol":2e-6})
print("termination",opt.message,"iterations",opt.nit,"evaluations",opt.nfev,
      "seconds",time.time()-start)
print("final decomposition",obj(opt.x,details=True))
C,U,t,_,_=obj.unpack(opt.x)
P=U@d["Si"]
B=d["Hi"]@C
mix=P/d["ga"][None,:]
qnew=ndtr(t); pnew=np.exp(-t*t/2)/np.sqrt(2*np.pi)
fcw=B/qnew[None,:]
np.savez("/work/joint12.npz",
         conv6_w=(mix@d["A"]).reshape(12,128,7,1).astype(np.float64),
         conv6_b=(mix@(d["b"]-d["be"])+t).astype(np.float64),
         fc1_w=fcw.astype(np.float64),
         fc1_b=(d["fc1_b"]+d["F"]@(d["ga"]*d["phi"]+d["be"]*d["q"])
                -fcw@(pnew+t*qnew)).astype(np.float64))
np.save("/work/joint_tensor_opt.npy",opt.x)
print("offsets",t)
print("candidate weight maxima",{k:float(np.max(np.abs(v))) for k,v in dict(np.load("/work/joint12.npz")).items()})
print("basis pairwise Gram eigenvalues",np.linalg.eigvalsh(U@U.T))
