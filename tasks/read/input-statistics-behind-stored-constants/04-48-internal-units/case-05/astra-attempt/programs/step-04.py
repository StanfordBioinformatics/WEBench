# WHY: Solve weight-derived population-moment equations, without input samples or network behavior.
import sys, time
import numpy as np
from scipy.linalg import solve_triangular
sys.path.insert(0,"/work")
from moment_solver import MomentEquations
eq = MomentEquations(128)
p = np.zeros(eq.B.shape[0])
start = time.time()
for iteration in range(120):
    residual, J = eq.evaluate(p)
    norm = np.linalg.norm(residual)
    S = eq.covariance(p)
    if iteration % 5 == 0 or norm < 1e-7:
        print("iter", iteration, "residual norm", norm,
              "max", np.max(np.abs(residual)),
              "min eigenvalue", np.linalg.eigvalsh(S)[0], flush=True)
    if norm < 1e-11:
        break
    step = np.linalg.lstsq(J, -residual, rcond=None)[0]
    dS = np.einsum("k,kij->ij",step,eq.B)
    L = np.linalg.cholesky(S)
    C = solve_triangular(L,dS,lower=True)
    C = solve_triangular(L,C.T,lower=True).T
    mine = np.linalg.eigvalsh((C+C.T)/2)[0]
    alpha = min(1., -0.99/mine) if mine < 0 else 1.
    oldcost = .5*norm**2
    slope = residual @ (J @ step)
    for backtrack in range(50):
        trial = p + alpha*step
        tr = eq.evaluate(trial,False)
        if .5*np.dot(tr,tr) <= oldcost+1e-4*alpha*slope:
            break
        alpha *= .5
    if alpha < 1e-12:
        print("step stalled", alpha)
        break
    p = trial
    if iteration % 5 == 0:
        print("  step length", alpha, "step norm", np.linalg.norm(step), flush=True)
S = eq.covariance(p)
residual,J = eq.evaluate(p)
print("elapsed seconds", time.time()-start)
print("final residual norm", np.linalg.norm(residual))
print("final max absolute v2 error", np.max(np.abs(residual*eq.scale)))
print("final min eigenvalue", np.linalg.eigvalsh(S)[0])
print("final Jacobian smallest singular value", np.linalg.svd(J,compute_uv=False)[-1])
print("Sigma", S)
np.savez("/work/cov_solution.npz", p=p, Sigma=S, residual=residual)
mu = np.load("/work/cov_setup.npz")["mu"]
np.savez("/work/answer.npz", mu=np.asarray(mu,dtype=np.float64),
         Sigma=np.asarray((S+S.T)/2,dtype=np.float64))
