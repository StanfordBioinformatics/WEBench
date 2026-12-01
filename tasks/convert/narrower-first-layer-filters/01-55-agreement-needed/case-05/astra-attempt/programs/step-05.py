# WHY: Check sensitivity of the weights-only metric to colour structure and downstream kernel norms.
import sys
sys.path.insert(0, "/work")
from kernel_metrics import *
from scipy.optimize import minimize
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
q /= np.linalg.norm(q,axis=1,keepdims=True)
iw = np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
li = np.log(iw)
li -= li.mean()

def metric(p, cutoff=0.06):
    alpha,blur,lr1,lr2,corr = p
    r1,r2 = np.exp(lr1),np.exp(lr2)
    cm = np.array([[1,0,0],[0,r1,corr*np.sqrt(r1*r2)],
                   [0,corr*np.sqrt(r1*r2),r2]])
    C = q.T @ cm @ q
    C *= 3/np.trace(C)
    R = spatial_metric(alpha,blur,cutoff,n=256)
    E = np.einsum("oci,cd,ij,odj->o",w,C,R,w,optimize=True)
    return R,C,E

start = np.array([1.35,0.4,np.log(.03),np.log(.015),0.0])
bounds = [(0.8,1.8),(0.02,0.9),(np.log(.003),np.log(.12)),
          (np.log(.001),np.log(.08)),(-.8,.8)]
records = []
for cutoff in [0.03,0.06,0.10]:
    for exponent in [0.0,1.0,None]:
        def objective(p):
            _,_,E = metric(p,cutoff)
            v = np.log(E)
            v -= v.mean()
            beta = np.clip(v@li/(li@li),0,2) if exponent is None else exponent
            return np.mean((v-beta*li)**2)
        res = minimize(objective,start,method="L-BFGS-B",bounds=bounds,
                       options={"ftol":1e-12,"maxiter":200})
        R,C,E = metric(res.x,cutoff)
        beta = np.clip((np.log(E)-np.log(E).mean())@li/(li@li),0,2)
        print("cutoff",cutoff,"norm exponent",exponent,
              "alpha,blur",np.round(res.x[:2],4),
              "chroma ratios",np.round(np.exp(res.x[2:4]),5),
              "chroma correlation",round(res.x[4],4),
              "norm exponent from weights",round(beta,4),
              "residual dispersion",round(np.sqrt(res.fun),5))
        if cutoff == 0.06 and exponent is None:
            print("colour metric:\n",np.round(C,5))
            print("spatial central row:",np.round(R[7],5))
            print("filter energies:",np.round(E,4))
        records.append(dict(cutoff=cutoff, exponent=exponent,
                            parameters=res.x.tolist(), dispersion=float(np.sqrt(res.fun))))
import json
with open("/work/metric_diagnostics.json","w") as f:
    json.dump(records,f,indent=2)
