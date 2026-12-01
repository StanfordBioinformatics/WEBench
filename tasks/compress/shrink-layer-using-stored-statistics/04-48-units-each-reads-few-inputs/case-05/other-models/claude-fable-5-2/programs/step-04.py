# WHY: numerically solve the task's moment equations for Sigma: v1_i = w_i^T Sigma w_i and v2_j = W2_j Cov(h) W2_j^T (Cov(h) in closed form as a function of Sigma). Unknown: Cholesky factor of Sigma (78 numbers); 144 equations. Objective depends only on the given constants/weights. No network is run.
import numpy as np, sys, time
sys.path.insert(0,'/work')
import lawlib as ll
from scipy.optimize import least_squares
np.set_printoptions(precision=5, suppress=True, linewidth=220)
W1,b1,m1,v1,g1,be1 = [np.asarray(W[k],dtype=np.float64) for k in ['W1','b1','m1','v1','g1','be1']]
W2,b2,m2,v2,g2,be2 = [np.asarray(W[k],dtype=np.float64) for k in ['W2','b2','m2','v2','g2','be2']]
st = ll.setup(W1,g1,be1)
sg = st['sg']
tr, tc = np.tril_indices(12)
def unpack(p):
    L = np.zeros((12,12)); L[tr,tc] = p; return L
def evaluate(p, n=400, jac=True):
    L = unpack(p)
    Z = W1@L
    nz = np.linalg.norm(Z,axis=1)
    q = sg[:,None]*Z/nz[:,None]
    Rho = q@q.T
    C,T = ll.cov_from_rho(Rho, st, n)
    v2m = np.einsum('ji,ik,jk->j', W2, C, W2)
    r = np.concatenate([nz**2/v1-1, v2m/v2-1])
    if not jac: return r
    J1 = 2*Z[:,None,:]*W1[:,:,None]/v1[:,None,None]
    Mall = W2[:,:,None]*W2[:,None,:]*T[None]/v2[:,None,None]
    MQ = Mall@q
    Mr = np.sum(Mall*Rho[None],axis=2)
    H = 2*(sg/nz)[None,:,None]*(MQ - Mr[:,:,None]*q[None])
    J2 = np.einsum('ia,jic->jac', W1, H)
    J = np.concatenate([J1[:,tr,tc], J2[:,tr,tc]],axis=0)
    return r, J

# start: block-diagonal Sigma from the linear v1 equations (min-norm solution has zero cross-block entries)
ia, ib = np.triu_indices(12)
A1 = W1[:,ia]*W1[:,ib]*np.where(ia==ib,1.0,2.0)
sol = np.linalg.lstsq(A1, v1, rcond=1e-10)[0]
S0 = np.zeros((12,12)); S0[ia,ib] = sol; S0 = S0 + S0.T - np.diag(np.diag(S0))
print('v1 linear system residual (rel):', np.linalg.norm(A1@sol-v1)/np.linalg.norm(v1))
print('Sigma0 (block diagonal):'); print(S0)
print('eig Sigma0', np.linalg.eigvalsh(S0))
L0 = np.linalg.cholesky(S0)
p0 = L0[tr,tc]

# finite-difference check of the Jacobian at a perturbed point
rng = np.random.default_rng(1)
pt = p0 + 0.05*rng.standard_normal(p0.size)
r,J = evaluate(pt)
Jfd = np.zeros_like(J)
for a in range(pt.size):
    e = np.zeros(pt.size); e[a] = 1e-6
    Jfd[:,a] = (evaluate(pt+e,jac=False)-evaluate(pt-e,jac=False))/2e-6
print('Jacobian check: max abs diff', np.max(np.abs(J-Jfd)), 'max |J|', np.max(np.abs(J)))

cache = {}
def f(p):
    key = p.tobytes()
    if cache.get('k') != key:
        cache['k'] = key; cache['r'], cache['J'] = evaluate(p)
    return cache['r']
def jf(p):
    f(p); return cache['J']
t0 = time.time()
res = least_squares(f, p0, jac=jf, method='lm', xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
print('LM from block-diagonal start: cost', res.cost, 'nfev', res.nfev, 'status', res.status, 'time', time.time()-t0)
r = res.fun
print('max |r1|', np.max(np.abs(r[:48])), 'max |r2|', np.max(np.abs(r[48:])), 'rms', np.sqrt(np.mean(r**2)))
p = res.x.copy()
# Gauss-Newton polish with more quadrature nodes
for it in range(6):
    r,J = evaluate(p, n=1600)
    dp = np.linalg.lstsq(J, -r, rcond=None)[0]
    print('  polish', it, 'max|r|', np.max(np.abs(r)), '|dp|', np.linalg.norm(dp))
    p = p + dp
r,J = evaluate(p, n=1600)
print('final max |r1|', np.max(np.abs(r[:48])), 'max |r2|', np.max(np.abs(r[48:])))
L = unpack(p); Sig = L@L.T
print('Sigma:'); print(Sig)
print('eig Sigma', np.linalg.eigvalsh(Sig))
d = np.sqrt(np.diag(Sig)); print('correlation matrix of x:'); print(Sig/np.outer(d,d))
print('singular values of Jacobian at solution:', np.linalg.svd(J, compute_uv=False))
np.savez('/work/sol_main.npz', Sigma=Sig, L=L, p=p, r=r)
