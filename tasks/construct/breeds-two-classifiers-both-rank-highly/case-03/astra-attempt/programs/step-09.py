# WHY: Construct weight-derived quadratic metrics and save them for norm-preserving tensor compression.
import sys,numpy as np
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from weight_compression import spatial_metric
D=np.load("/work/source_weights.npz")

def gram(w,C,rho):
    n,ci,kh,kw=w.shape
    pos=np.array([(i,j) for i in range(kh) for j in range(kw)])
    S=spatial_metric(pos,rho)
    V=w.reshape(n,ci,-1)
    CV=np.einsum('ij,njp,pq->niq',C,V,S,optimize=True)
    return V.reshape(n,-1)@CV.reshape(n,-1).T

first=[D["t1_conv1_w"],D["t2_b1_w"]]
def rgb_metric(p):
    s=np.exp(p[:3]);corr=p[3]
    return np.outer(s,s)*((1-corr)*np.eye(3)+corr*np.ones((3,3)))
def obj(p):
    C=rgb_metric(p)
    e=np.concatenate([np.diag(gram(w,C,p[4])) for w in first])
    return np.mean(np.log(e)**2)+.002*np.sum(p[:3]**2)
fit=minimize(obj,np.array([0.,0.,0.,.92,.95]),method="L-BFGS-B",
             bounds=[(-1,1)]*3+[(.3,.995),(.8,.99)],
             options={"maxiter":150,"ftol":1e-13})
C0=rgb_metric(fit.x);rho0=float(fit.x[4])
print("RGB metric",C0,"spatial rho",rho0,"weight objective",fit.fun)
out={"C0":C0,"rho0":np.array(rho0)}
G=gram(D["t2_b1_w"],C0,rho0)
for layer in [2,3,4]:
    n=len(G)
    G=G/np.sqrt(np.outer(np.diag(G),np.diag(G)))
    # A prescribed PSD polynomial kernel of weight-row angles.
    K=.75*G+.25*(G*G)
    w=D[f"t2_b{layer}_w"]
    def metric(p):
        mix,rho=p
        C=(1-mix)*np.eye(n)+mix*K
        e=np.diag(gram(w,C,rho))
        scale=np.exp(-np.mean(np.log(e)))
        return C*scale,scale,e
    def objective(p):
        C,scale,e=metric(p)
        return np.var(np.log(e))+.005*(p[0]-.6)**2+.005*(p[1]-.6)**2
    fit=minimize(objective,[.6,.6],method="L-BFGS-B",
                 bounds=[(0,.98),(.05,.98)],
                 options={"maxiter":150,"ftol":1e-13})
    C,scale,e=metric(fit.x)
    rho=float(fit.x[1])
    print("input to block",layer,"angle-kernel mix",fit.x[0],"spatial rho",rho,
          "metric scale",scale,"log-energy dispersion",np.std(np.log(e)))
    out[f"C{layer-1}"]=C;out[f"rho{layer-1}"]=np.array(rho)
    G=gram(w,C,rho)
np.savez("/work/weight_metrics.npz",**out)
