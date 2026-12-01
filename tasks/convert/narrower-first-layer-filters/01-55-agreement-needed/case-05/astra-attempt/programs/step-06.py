# WHY: Account analytically for padding support and inspect DC-preserving, energy-corrected kernel projections.
import sys, json
sys.path.insert(0, "/work")
from kernel_metrics import *
from scipy.optimize import minimize
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
q = np.array([[1,1,1],[1,0,-1],[1,-2,1]],dtype=float)
q /= np.linalg.norm(q,axis=1,keepdims=True)
li = np.log(np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3))))
li -= li.mean()

centres = np.arange(0,64,2)
vy = ((centres[:,None]+POS[None,:,0] >= 0) &
      (centres[:,None]+POS[None,:,0] < 64)).astype(float)
vx = ((centres[:,None]+POS[None,:,1] >= 0) &
      (centres[:,None]+POS[None,:,1] < 64)).astype(float)
presence = (vy.T@vy/32) * (vx.T@vx/32)

def metric(p,cutoff):
    alpha,blur,lr1,lr2,corr = p
    r1,r2 = np.exp(lr1),np.exp(lr2)
    cm = np.array([[1,0,0],[0,r1,corr*np.sqrt(r1*r2)],
                   [0,corr*np.sqrt(r1*r2),r2]])
    C = q.T@cm@q
    C *= 3/np.trace(C)
    R = spatial_metric(alpha,blur,cutoff,n=256)*presence
    E = np.einsum("oci,cd,ij,odj->o",w,C,R,w,optimize=True)
    return R,C,E

start = [1.4,0.35,np.log(.065),np.log(.014),-.07]
bounds = [(0.8,1.85),(0.01,0.9),(np.log(.003),np.log(.15)),
          (np.log(.001),np.log(.08)),(-.8,.8)]
Rs,Cs,records = [],[],[]
for cutoff in [0.03,0.06,0.10]:
    def objective(p):
        _,_,E = metric(p,cutoff)
        v = np.log(E)
        v -= v.mean()
        beta = np.clip(v@li/(li@li),0,2)
        return np.mean((v-beta*li)**2)
    res = minimize(objective,start,method="L-BFGS-B",bounds=bounds,
                   options={"ftol":1e-12,"maxiter":250})
    R,C,E = metric(res.x,cutoff)
    print("cutoff",cutoff,"parameters",np.round(res.x,5),
          "dispersion",round(float(np.sqrt(res.fun)),5))
    print("outer-mid redistribution:\n", np.round(projection(R)[:,5].reshape(3,3),4))
    Rs.append(R); Cs.append(C)
    records.append({"cutoff":cutoff,"parameters":res.x.tolist(),"dispersion":float(np.sqrt(res.fun))})

R = np.mean(Rs,axis=0)
C = np.mean(Cs,axis=0)
A = R[np.ix_(KEEP,KEEP)]
T = projection(R)
P = np.einsum("ij,ocj->oci",T,w)
dc_basis = np.linalg.solve(A,np.ones(9))
dc_basis /= dc_basis.sum()
D = w.sum(axis=2,keepdims=True)*dc_basis[None,None,:]

def energy(a,B):
    return np.einsum("oci,cd,ij,odj->o",a,C,B,a,optimize=True)

E = energy(w,R)
EP = energy(P,A)
ED = energy(D,A)
gain = np.sqrt(np.maximum(E-ED,0)/np.maximum(EP-ED,1e-15))
feasible = E >= ED
print("DC minimum-energy kernel basis:\n",np.round(dc_basis.reshape(3,3),5))
print("filter; projected/source energy; minimum-DC/source energy; AC gain; feasible")
for o in range(32):
    print(o, round(EP[o]/E[o],4), round(ED[o]/E[o],4),
          round(gain[o],4), bool(feasible[o]))
print("metric colour matrix:\n",np.round(C,5))
print("metric eigenvalue range:",np.linalg.eigvalsh(R)[[0,-1]])
np.savez("/work/conversion_metric.npz",R=R,C=C,presence=presence,T=T,
         projection=P,dc=D,source_energy=E,projection_energy=EP,
         dc_energy=ED,energy_gain=gain)
with open("/work/padding_metric_diagnostics.json","w") as f:
    json.dump(records,f,indent=2)
