# WHY: Estimate a compact kernel-space metric from folded-filter norm balance, using weights only.
import sys
sys.path.insert(0, "/work")
from kernel_metrics import *
from scipy.optimize import minimize
z = np.load("/work/source_weights.npz")
w = z["conv1_w"]
importance = np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))

def evaluate(p, cutoff=0.06):
    alpha, blur, rho = p
    R = spatial_metric(alpha,blur,cutoff,n=128)
    E = color_energy(w,R,rho)
    return R,E

def fit(cutoff, exponent):
    def obj(p):
        _,E = evaluate(p,cutoff)
        loge = np.log(E) - exponent*np.log(importance)
        return np.var(loge)
    ans = minimize(obj,[1.3,0.55,0.95],method="L-BFGS-B",
                   bounds=[(0.8,1.7),(0.0,0.9),(0.8,0.995)],
                   options={"ftol":1e-12, "maxiter":200})
    return ans

for cutoff in [0.03,0.06,0.12]:
    for exp in [0.0,1.0,2.0]:
        res = fit(cutoff,exp)
        R,E = evaluate(res.x,cutoff)
        print("cutoff",cutoff,"downstream norm exponent",exp,
              "parameters (alpha, blur, rho)", np.round(res.x,5),
              "log-norm dispersion",round(np.sqrt(res.fun),5),
              "median energy",round(float(np.median(E)),4))
        if cutoff == 0.06 and exp == 0.0:
            print("per-filter energy:",np.round(E,4))
            T = projection(R)
            P = np.einsum("ij,ocj->oci",T,w.reshape(32,3,15))
            EP = color_energy(P,R[np.ix_(KEEP,KEEP)],res.x[2])
            print("retained-energy ratios:",np.round(EP/E,4))
            for j in [0,5,10]:
                print("outer position",POS[j],"\n",np.round(T[:,j].reshape(3,3),4))
