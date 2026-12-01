# WHY: Solve the stored population-moment equations with a positive-definite covariance barrier.
import sys, time
sys.path.insert(0,"/work")
import numpy as np
import moments as M
from pathlib import Path

solver = r'''
import numpy as np
import moments as M

def solve(u, barriers=(0.03,0.003,0.0003,0.00003,0.0000003,0.000000003,0.0)):
    u = u.copy()
    records = []
    for tau in barriers:
        for it in range(80):
            S = M.sigma(u)
            sign,ld = np.linalg.slogdet(S)
            assert sign>0 and np.linalg.eigvalsh(S)[0]>0
            r,J,pred = M.equations(u)
            inv = np.linalg.inv(S)
            ISB = np.einsum("ab,kbc->kac",inv,M.SB)
            grad = J.T@r-tau*np.trace(ISB,axis1=1,axis2=2)
            H = J.T@J+tau*np.einsum("iab,jba->ij",ISB,ISB)
            step = np.linalg.solve(H+1e-13*np.eye(len(u)),-grad)
            slope = grad@step
            if np.max(np.abs(grad))<1e-10 or -slope<1e-22:
                break
            DS = np.einsum("k,kij->ij",step,M.SB)
            chol = np.linalg.cholesky(S)
            temp = np.linalg.solve(chol,DS)
            rel = np.linalg.solve(chol,temp.T).T
            mineig = np.linalg.eigvalsh((rel+rel.T)/2)[0]
            alpha = min(1.0,-0.99/mineig) if mineig<0 else 1.0
            f = 0.5*(r@r)-tau*ld
            accepted = False
            for bt in range(60):
                un = u+alpha*step
                Sn = M.sigma(un)
                if np.linalg.eigvalsh(Sn)[0]<=0:
                    alpha *= 0.5
                    continue
                rn,pn = M.equations(un,jac=False)
                fn = 0.5*(rn@rn)-tau*np.linalg.slogdet(Sn)[1]
                if fn <= f+1e-4*alpha*slope+1e-20:
                    u = un
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                print("Line search stopped",tau,it,float(np.max(np.abs(grad))))
                break
            if it%10==0:
                print("tau",tau,"it",it,"resnorm",float(np.linalg.norm(rn)),
                      "min_eig",float(np.linalg.eigvalsh(Sn)[0]),"alpha",float(alpha),flush=True)
        rr,JJ,pp = M.equations(u)
        eig = np.linalg.eigvalsh(M.sigma(u))
        records.append([tau,it,np.linalg.norm(rr),eig[0]])
        print("stage",tau,"iterations",it,"resnorm",np.linalg.norm(rr),
              "min_eig",eig[0],flush=True)
    return u,np.array(records)
'''
Path("/work/solve_moments.py").write_text(solver)
from solve_moments import solve
start = time.time()
u,records = solve(np.zeros(M.N.shape[1]))
S = M.sigma(u)
S = (S+S.T)/2
r,J,pred = M.equations(u,nodes=160)
print("Elapsed seconds:",time.time()-start)
print("Max absolute v2 residual:",np.max(np.abs(pred-M.D["v2"])))
print("Max relative v2 residual:",np.max(np.abs(r)))
print("Max absolute v1 residual:",np.max(np.abs(np.einsum("ia,ab,ib->i",M.D["W1"],S,M.D["W1"])-M.D["v1"])))
print("Sigma eigenvalues:",np.linalg.eigvalsh(S))
print("Sigma:\n",S)
np.savez("/work/cov_solution.npz",u=u,records=records,Sigma=S)
np.savez("/work/answer.npz",mu=np.load("/work/mu.npy").astype(np.float64),Sigma=S.astype(np.float64))
