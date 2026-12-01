# WHY: Refine moment-based sensor inference using the full source covariance and
# derive an affine correction analytically. No network is evaluated.
import numpy as np
from scipy.special import ndtr, ndtri
from scipy.stats import qmc
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
Q = np.load("/work/pair_posterior.npz")
C, planes = E["C"], E["planes"].astype(int)
mu = S["mu"]
m, scatter = Q["mean"], Q["scatter"]
n = len(E["deploy_x"])
K = np.linalg.inv(C)
Kblock = np.zeros((12,12))
for ix in planes:
    Kblock[np.ix_(ix,ix)] = np.linalg.inv(C[np.ix_(ix,ix)])
Delta = K-Kblock
pair_weights = [Q[f"weights{b}"].reshape(241,101) for b in range(6)]
theta_cdfs = [np.cumsum(p.sum(1)) for p in pair_weights]
gain_cdfs = [np.cumsum(p/p.sum(1)[:,None],axis=1) for p in pair_weights]
beta_nodes, beta_w = Q["beta_nodes"], Q["beta_weights"]
grid_t, grid_l = Q["theta"], Q["loggain"]
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)

all_params, all_logw, all_repl = [], [], []
for rep in range(2):
    uniforms = qmc.Sobol(24, scramble=True, seed=9371+rep).random_base2(17)
    for start in range(0,len(uniforms),4096):
        u = uniforms[start:start+4096]
        N = len(u)
        A = np.zeros((N,12,12))
        B = np.zeros_like(A)
        beta = np.zeros((N,12))
        params = np.empty((N,6,4))
        for b, ix in enumerate(planes):
            ti = np.searchsorted(theta_cdfs[b],u[:,4*b],side="right").clip(0,240)
            gcdf = gain_cdfs[b][ti]
            gi = np.sum(gcdf < u[:,4*b+1,None],axis=1).clip(0,100)
            idx = ti*101+gi
            a, bb = Q["A"][idx], Q["B"][idx]
            A[:,ix[:,None],ix[None,:]] = a
            B[:,ix[:,None],ix[None,:]] = bb
            center = Q[f"center{b}"][idx]
            V = Q[f"V{b}"][idx]
            slope = V[:,1,0]/V[:,0,0]
            sd1 = np.sqrt(V[:,0,0])
            sd2 = np.sqrt(V[:,1,1]-V[:,0,1]*slope)
            c2 = center[:,1,None] + slope[:,None]*(beta_nodes[None,:]-center[:,0,None])
            low = (-1.5-c2)/sd2[:,None]
            high = (1.5-c2)/sd2[:,None]
            Z = np.where(low>0, ndtr(-low)-ndtr(-high), ndtr(high)-ndtr(low))
            pw = phi((beta_nodes[None,:]-center[:,0,None])/sd1[:,None])
            pw *= beta_w[None,:]*Z
            pw /= pw.sum(1)[:,None]
            bi = np.sum(np.cumsum(pw,axis=1) < u[:,4*b+2,None],axis=1).clip(0,len(beta_nodes)-1)
            beta1 = beta_nodes[bi]
            cond_mean = center[:,1] + slope*(beta1-center[:,0])
            a0 = (-1.5-cond_mean)/sd2
            b0 = (1.5-cond_mean)/sd2
            # Use a survival-probability form in the upper tail.
            cdfval = ndtr(a0)+u[:,4*b+3]*(ndtr(b0)-ndtr(a0))
            survival = ndtr(-a0)-u[:,4*b+3]*(ndtr(-a0)-ndtr(-b0))
            z = np.where(a0>0, -ndtri(np.clip(survival,1e-15,1-1e-15)),
                         ndtri(np.clip(cdfval,1e-15,1-1e-15)))
            beta2 = cond_mean+sd2*z
            beta[:,ix[0]], beta[:,ix[1]] = beta1,beta2
            params[:,b,:] = np.column_stack((grid_t[idx],grid_l[idx],beta1,beta2))
        original_scatter = B @ scatter @ np.swapaxes(B,1,2)
        delta = np.einsum("nij,nj->ni",B,m[None,:]-beta)-mu
        logw = (-0.5*np.einsum("ij,nji->n",Delta,original_scatter)
                -0.5*n*np.einsum("ni,ij,nj->n",delta,Delta,delta))
        all_params.append(params)
        all_logw.append(logw)
        all_repl.append(np.full(N,rep,dtype=np.int8))
params = np.concatenate(all_params)
logw = np.concatenate(all_logw)
replicas = np.concatenate(all_repl)
weights = np.exp(logw-logw.max())
weights /= weights.sum()
np.savez_compressed("/work/calibration_samples.npz",
                    params=params, logw=logw, replicas=replicas)
print("importance effective sample size",1/np.sum(weights**2),"of",len(weights))
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b in range(6):
    avg = np.einsum("n,nj->j",weights,params[:,b])
    var = np.einsum("n,nj->j",weights,(params[:,b]-avg)**2)
    print("pair",b,"mean [theta degrees, loggain, beta_i, beta_j]",
          avg*np.array([180/np.pi,1,1,1]))
    print("sd",np.sqrt(var)*np.array([180/np.pi,1,1,1]))

def moments(w):
    EA = np.zeros((12,12))
    Em = np.zeros(12)
    Esecond = np.zeros((12,12))
    EB = np.zeros((12,12))
    EBbeta = np.zeros(12)
    for start in range(0,len(params),8192):
        p = params[start:start+8192]
        ww = w[start:start+8192]
        N = len(p)
        A = np.zeros((N,12,12))
        B = np.zeros_like(A)
        beta = np.zeros((N,12))
        for b,ix in enumerate(planes):
            th,lg = p[:,b,0],p[:,b,1]
            gg,cs,sn = np.exp(lg),np.cos(th),np.sin(th)
            A[:,ix[0],ix[0]] = A[:,ix[1],ix[1]] = gg*cs
            A[:,ix[0],ix[1]] = -gg*sn
            A[:,ix[1],ix[0]] = gg*sn
            B[:,ix[0],ix[0]] = B[:,ix[1],ix[1]] = cs/gg
            B[:,ix[0],ix[1]] = sn/gg
            B[:,ix[1],ix[0]] = -sn/gg
            beta[:,ix] = p[:,b,2:]
        mm = np.einsum("nij,j->ni",A,mu)+beta
        EA += np.einsum("n,nij->ij",ww,A)
        Em += np.einsum("n,ni->i",ww,mm)
        Esecond += np.einsum("n,nij->ij",ww,A @ C @ np.swapaxes(A,1,2))
        Esecond += np.einsum("n,ni,nj->ij",ww,mm,mm)
        EB += np.einsum("n,nij->ij",ww,B)
        EBbeta += np.einsum("n,nij,nj->i",ww,B,beta)
    Vprime = Esecond-np.outer(Em,Em)
    cross = C @ EA.T
    L = np.linalg.solve(Vprime,cross.T).T
    residual = C-L@cross.T
    return dict(EA=EA, mprime=Em, Vprime=Vprime, L=L,
                EB=EB, EBbeta=EBbeta, residual=(residual+residual.T)/2)
stats = moments(weights)
np.savez("/work/calibration_moments.npz",**stats)
U = S["P"] @ stats["residual"] @ S["P"].T
print("posterior predictive mean",stats["mprime"])
print("standardized affine reconstruction residual eigenvalues",np.linalg.eigvalsh(U))
print("total standardized reconstruction MSE",np.trace(U))
for rep in range(2):
    wr = weights*(replicas==rep)
    wr /= wr.sum()
    rr = moments(wr)
    print("replica",rep,"max difference in predictive mean",
          np.max(np.abs(rr["mprime"]-stats["mprime"])),
          "max difference in correction",np.max(np.abs(rr["L"]-stats["L"])))
