# WHY: Verify moment-only inference, check its numerical convergence, and construct the optimal affine reconstruction under that working model.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import sys, numpy as np
sys.path.insert(0,"/work")
from calibration import Calibration
M=Calibration()
D=np.load("/work/source_arrays.npz")

# Independently verify the likelihood algebra using matrices, not network evaluations.
pilot=np.load("/work/posterior_pilot.npz")["parameters"]
errors=[]
for p in pilot[:10]:
    A=np.zeros((12,12))
    for k in range(6):
        th,h=p[k,:2]
        A[2*k:2*k+2,2*k:2*k+2]=np.exp(h)*np.array(
            [[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    beta=p[:,2:].ravel()
    L=np.linalg.inv(A)
    r=L@(M.m-beta)-M.mu
    direct=(M.n*np.linalg.slogdet(A)[1]
            +.5*(M.n-1)*np.trace(M.Q@L@M.S@L.T)
            +.5*M.n*r@M.Q@r)
    errors.append(abs(direct-M.energy(p[None])[0]))
print("Maximum likelihood-algebra discrepancy:",max(errors))

runs=[]
for seed in [37019,78107]:
    p,e,h=M.sample(N=32768,seed=seed,sweeps=20,final_sweeps=140)
    np.savez(f"/work/posterior_{seed}.npz",parameters=p,energy=e,history=h,order=M.order)
    runs.append(p)

C=np.load("/work/moment_stats.npz")["C"]
mu=D["mu"]; P=D["P"]; planes=D["planes"].astype(int)
def calibration_moments(p):
    N=len(p)
    A=np.zeros((N,12,12))
    beta=np.zeros((N,12))
    for k,(i,j) in enumerate(planes):
        c=np.exp(p[:,k,1])*np.cos(p[:,k,0])
        s=np.exp(p[:,k,1])*np.sin(p[:,k,0])
        A[:,i,i]=c; A[:,i,j]=-s
        A[:,j,i]=s; A[:,j,j]=c
        beta[:,i]=p[:,k,2]; beta[:,j]=p[:,k,3]
    amean=A.mean(0)
    centers=A@mu+beta
    center=centers.mean(0)
    predictive_cov=(A@C@A.transpose(0,2,1)).mean(0)+np.cov(centers,rowvar=False,ddof=0)
    inverse_affine=np.linalg.solve(predictive_cov,amean@C).T
    return center,P@inverse_affine,amean,predictive_cov,inverse_affine

m1=calibration_moments(runs[0]); m2=calibration_moments(runs[1])
print("Independent-run maximum center difference:",np.max(np.abs(m1[0]-m2[0])))
print("Independent-run relative preprocessing difference:",np.linalg.norm(m1[1]-m2[1])/np.linalg.norm(m1[1]))
p=np.concatenate(runs)
center,Pnew,Amean,V,B=calibration_moments(p)
residual=np.eye(12)-P@C@Amean.T@np.linalg.solve(V,Amean@C)@P.T
residual=(residual+residual.T)/2
print("Posterior angle means, degrees:",p[:,:,0].mean(0)*180/np.pi)
print("Posterior gain means:",np.exp(p[:,:,1]).mean(0))
print("New preprocessing center:",center)
print("Whitened affine-reconstruction residual eigenvalues:",np.linalg.eigvalsh(residual))
print("Mean squared whitened reconstruction error:",np.trace(residual))
print("Posterior angle probability > 60 degrees:",(p[:,:,0]>np.pi/3).mean(0))
ans={k:np.array(D[k],dtype=np.float64,copy=True) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
ans["mu"]=center.astype(np.float64)
ans["P"]=Pnew.astype(np.float64)
np.savez("/work/answer.npz",**ans)
np.savez("/work/calibration_summary.npz",center=center,Pnew=Pnew,Amean=Amean,
         predictive_cov=V,inverse_affine=B,residual=residual,
         parameter_mean=p.mean(0),parameter_sd=p.std(0))
print("Saved /work/answer.npz")
print("Largest submitted magnitude:",max(np.max(np.abs(a)) for a in ans.values()))
print("Nonlinear classifier arrays unchanged:",all(np.array_equal(ans[k],D[k]) for k in ["W1","b1","W2","b2","W3","b3"]))
