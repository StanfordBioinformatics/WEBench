# WHY: Solve the weight-derived population-moment equations with positive-definite covariance constraints.
import sys, time
import numpy as np
sys.path.insert(0,"/work")
from moment_solver import MomentSystem

s = MomentSystem(96)
t = np.zeros(len(s.DS))
history = []
start = time.time()
for it in range(80):
    f,J = s.evaluate(t)
    S = s.covariance(t)
    eig = np.linalg.eigvalsh(S)
    err = np.linalg.norm(f)
    raw = np.max(np.abs(f*s.scale))
    print(f"{it:2d}  residual_norm={err:.12g}  max_abs={raw:.12g}  eig_min={eig[0]:.9g}")
    history.append([it,err,raw,eig[0]])
    if raw < 2e-12:
        break
    step = np.linalg.lstsq(J,-f,rcond=None)[0]
    slope = f @ (J@step)
    alpha = 1.0
    accepted = False
    for bt in range(50):
        newt = t+alpha*step
        if np.linalg.eigvalsh(s.covariance(newt))[0] > 1e-12:
            newf = s.evaluate(newt,False)
            if np.dot(newf,newf) <= np.dot(f,f)+1e-4*alpha*2*slope:
                accepted = True
                break
        alpha *= 0.5
    print("    step norm / accepted fraction:",np.linalg.norm(step),alpha)
    if not accepted or alpha < 1e-13:
        print("Line search stalled.")
        break
    t = newt

Sigma = s.covariance(t)
Sigma = (Sigma+Sigma.T)/2
np.savez("/work/solved_moments.npz",t=t,history=np.array(history))
np.savez("/work/answer.npz",mu=np.asarray(s.mu,dtype=np.float64),
         Sigma=np.asarray(Sigma,dtype=np.float64))
print("Elapsed seconds:",time.time()-start)
print("mu:",s.mu)
print("Sigma:\n",Sigma)
print("Covariance eigenvalues:",np.linalg.eigvalsh(Sigma))
