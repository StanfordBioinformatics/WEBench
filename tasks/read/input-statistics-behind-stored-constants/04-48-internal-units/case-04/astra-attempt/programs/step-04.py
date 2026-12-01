# WHY: Improve the numerical solution of the same weight-only moment equations without approaching invalid covariances.
import sys, time
import numpy as np
sys.path.insert(0,"/work")
from moment_solver import MomentSystem

s = MomentSystem(96)
t = np.zeros(len(s.DS))
trace = []
start = time.time()
taus = [1., .1, .01, .001, 1e-4, 1e-5, 1e-6, 1e-7,
        1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 0.]
for tau in taus:
    for it in range(100):
        S = s.covariance(t)
        sign,logdet = np.linalg.slogdet(S)
        f,J = s.evaluate(t)
        cost = .5*(f@f)-tau*logdet
        grad = J.T@f
        H = J.T@J
        if tau:
            inv = np.linalg.inv(S)
            T = np.einsum("ab,kbc->kac",inv,s.DS)
            grad -= tau*np.trace(T,axis1=1,axis2=2)
            H += tau*np.einsum("kab,lba->kl",T,T)
        step = np.linalg.solve(H,-grad)
        slope = grad@step
        trace.append([tau,it,np.linalg.norm(f),np.linalg.eigvalsh(S)[0],-slope])
        if -slope < 1e-20 or (tau == 0 and np.max(np.abs(f*s.scale)) < 2e-12):
            break
        alpha = 1.
        accepted = False
        for bt in range(55):
            newt = t+alpha*step
            newS = s.covariance(newt)
            if np.linalg.eigvalsh(newS)[0] > 1e-14:
                newf = s.evaluate(newt,False)
                newcost = .5*(newf@newf)-tau*np.linalg.slogdet(newS)[1]
                if newcost <= cost+1e-4*alpha*slope:
                    accepted = True
                    break
            alpha *= .5
        if not accepted:
            print("Line-search numerical limit at tau",tau,"iteration",it)
            break
        t = newt
    f = s.evaluate(t,False)
    print(f"tau={tau:g} it={it+1} norm={np.linalg.norm(f):.12g} "
          f"max_abs={np.max(np.abs(f*s.scale)):.12g} "
          f"min_eig={np.linalg.eigvalsh(s.covariance(t))[0]:.9g}")

Sigma = s.covariance(t)
Sigma = (Sigma+Sigma.T)/2
np.savez("/work/solved_barrier.npz",t=t,trace=np.array(trace))
np.savez("/work/answer.npz",mu=np.asarray(s.mu,dtype=np.float64),
         Sigma=np.asarray(Sigma,dtype=np.float64))
print("Elapsed seconds:",time.time()-start)
print("Final covariance eigenvalues:",np.linalg.eigvalsh(Sigma))
print("Final maximum absolute variance discrepancy:",np.max(np.abs(s.evaluate(t,False)*s.scale)))
