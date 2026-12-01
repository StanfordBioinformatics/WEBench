# WHY: Integrate bounded sensor-parameter uncertainty using only mean/covariance equations, not network behavior.
import numpy as np
from scipy.special import ndtri, gammaln
from scipy.stats import qmc, chi2
import sys
sys.path.insert(0,"/work")
import moment_model as mm

D = np.load("/work/source_arrays.npz")
F = np.load("/work/covariance_solution.npz")
C, S, m, mu = mm.C, mm.S, mm.m, mm.mu
qhat, Q = F["q"], F["Q"]
planes = mm.planes
Ci = np.linalg.inv(C)
basis = np.zeros((12,12,12))
Jinv = np.array([[0.,1.],[-1.,0.]])
for b, inds in enumerate(planes):
    basis[b][np.ix_(inds,inds)] = np.eye(2)
    basis[b+6][np.ix_(inds,inds)] = Jinv
K = np.empty((12,12))
for i in range(12):
    for j in range(12):
        K[i,j] = np.trace(Ci @ basis[i] @ S @ basis[j].T)
K = (K+K.T)/2
logdetC = np.linalg.slogdet(C)[1]
f0 = mm.objective(qhat,False)
Lq = np.linalg.cholesky(Q)
Ld = np.linalg.cholesky(C/64)
df = 12
lognorm = (gammaln((df+12)/2)-gammaln(df/2)
           -6*np.log(df*np.pi)-.5*np.linalg.slogdet(Q)[1])
allq, alld, allw = [], [], []
N = 2**20
sob = qmc.Sobol(d=25, scramble=True, seed=42017)
valid_q = 0
valid_joint = 0
for start in range(0,N,16384):
    U = np.clip(sob.random(16384),1e-12,1-1e-12)
    v = ndtri(U[:,:12])
    h = chi2.ppf(U[:,12],df)/df
    t = v/np.sqrt(h[:,None])
    q = qhat + t@Lq.T
    r2 = np.sum(t*t,axis=1)
    logproposal = lognorm - (df+12)/2*np.log1p(r2/df)
    ok = ((np.max(np.abs(q[:,:6]),axis=1)<=mm.lim)
          & (np.max(np.abs(q[:,6:]),axis=1)<=.4))
    valid_q += int(ok.sum())
    q, logproposal = q[ok], logproposal[ok]
    delta = ndtri(U[ok,13:])@Ld.T
    nn = len(q)
    a = np.zeros((nn,12,12))
    g = np.exp(q[:,6:])
    c, s = np.cos(q[:,:6]),np.sin(q[:,:6])
    for b,(i,j) in enumerate(planes):
        a[:,i,i]=g[:,b]*c[:,b]
        a[:,j,j]=g[:,b]*c[:,b]
        a[:,i,j]=-g[:,b]*s[:,b]
        a[:,j,i]=g[:,b]*s[:,b]
    beta = m - np.einsum("nij,nj->ni",a,mu+delta)
    keep = np.max(np.abs(beta),axis=1)<=1.5
    valid_joint += int(keep.sum())
    q, delta, logproposal = q[keep],delta[keep],logproposal[keep]
    vcoef = np.concatenate((np.exp(-q[:,6:])*np.cos(q[:,:6]),
                            np.exp(-q[:,6:])*np.sin(q[:,:6])),axis=1)
    tr = np.einsum("ni,ij,nj->n",vcoef,K,vcoef,optimize=True)
    f = .5*mm.nu*(logdetC+4*q[:,6:].sum(axis=1)+tr)
    lw = -(f-f0)-logproposal
    allq.append(q); alld.append(delta); allw.append(lw)
q = np.concatenate(allq)
delta = np.concatenate(alld)
lw = np.concatenate(allw)
weights = np.exp(lw-lw.max())
weights /= weights.sum()
ess = 1/np.sum(weights**2)
def avg(x):
    return np.einsum("n,n...->...",weights,x)
a = np.zeros((len(q),12,12))
ainv = np.zeros_like(a)
for b,(i,j) in enumerate(planes):
    g = np.exp(q[:,6+b]); c = np.cos(q[:,b]); s = np.sin(q[:,b])
    a[:,i,i]=g*c; a[:,j,j]=g*c; a[:,i,j]=-g*s; a[:,j,i]=g*s
    ainv[:,i,i]=c/g; ainv[:,j,j]=c/g; ainv[:,i,j]=s/g; ainv[:,j,i]=-s/g
adelta = np.einsum("nij,nj->ni",a,delta)
betas = m - np.einsum("nij,j->ni",a,mu)-adelta
V = a@C@np.swapaxes(a,1,2)
Abar, Bbar, dbar = avg(a), avg(ainv), avg(delta)
tbar = avg(adelta)
Vbar = avg(V)
Tcov = avg(adelta[:,:,None]*adelta[:,None,:])-np.outer(tbar,tbar)
Vpred = Vbar+Tcov
mpred = m-tbar
# Analytic best linear source-reading estimator under the moment uncertainty model.
L = np.linalg.solve(Vpred, Abar@C).T
Verr = C-L@Abar@C
P = D["P"]
print("proposals:",N,"within angle/gain bounds:",valid_q,"within all bounds:",valid_joint)
print("importance effective sample size:",ess,"maximum normalized weight:",weights.max())
np.set_printoptions(precision=6,suppress=True,linewidth=140)
print("posterior mean angles:",avg(q[:,:6]))
print("posterior angle s.d.:",np.sqrt(avg(q[:,:6]**2)-avg(q[:,:6])**2))
print("posterior mean gains:",avg(np.exp(q[:,6:])))
print("posterior mean offsets:",avg(betas))
print("posterior mean source-mean adjustment:",dbar)
print("predictive new-sensor mean:",mpred)
print("predictive mean adjustment:",mpred-m)
print("whitened calibration error eigenvalues:",np.linalg.eigvalsh(P@Verr@P.T))
print("whitened calibration RMS per coordinate:",np.sqrt(np.trace(P@Verr@P.T)/12))
print("linear estimator determinant:",np.linalg.det(L))
np.savez("/work/moment_posterior.npz",q=q,delta=delta,weights=weights,
         Abar=Abar,Bbar=Bbar,dbar=dbar,tbar=tbar,Vbar=Vbar,Tcov=Tcov,
         Vpred=Vpred,mpred=mpred,L=L,Verr=Verr)
