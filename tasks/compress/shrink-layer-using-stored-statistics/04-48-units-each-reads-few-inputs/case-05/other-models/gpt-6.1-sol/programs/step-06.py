# WHY: Recover the Gaussian covariance from population constants using an always-positive-definite parameterization.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0,"/work")
import moments as M
from pathlib import Path
text=r'''
import numpy as np
import moments as M
li,lj=np.tril_indices(12)
diag=li==lj
def unpack(theta):
    L=np.zeros((12,12))
    v=theta.copy()
    v[diag]=np.exp(v[diag])
    L[li,lj]=v
    return L
def pack(S):
    L=np.linalg.cholesky(S)
    p=L[li,lj].copy()
    p[diag]=np.log(p[diag])
    return p
def equation(theta,jac=False):
    L=unpack(theta)
    AL=M.A@L
    vv=np.sum(AL*AL,axis=1)
    rr=np.sum(AL[M.pi]*AL[M.pj],axis=1)
    den=np.sqrt(vv[M.pi]*vv[M.pj])
    rho=np.clip(rr/den,-1,1)
    cp,dp=M.pair_moments(rho)
    vout=M.fixedvar+M.P@cp
    res=np.concatenate((vv-1,(vout-M.target)/M.target))
    if not jac:
        return res
    scale=np.ones(78)
    scale[diag]=L[li[diag],lj[diag]]
    dv=2*M.A[:,li]*AL[:,lj]*scale
    dr=(M.A[M.pi][:,li]*AL[M.pj][:,lj]+M.A[M.pj][:,li]*AL[M.pi][:,lj])*scale
    dr=(dr-0.5*rr[:,None]*(dv[M.pi]/vv[M.pi,None]+dv[M.pj]/vv[M.pj,None]))/den[:,None]
    Jout=((M.P*dp)@dr)/M.target[:,None]
    return np.vstack((dv,Jout))
'''
Path("/work/spd_equations.py").write_text(text)
import spd_equations as E
p0=E.pack(M.Smin)
direc=np.cos(np.arange(78)); direc/=np.linalg.norm(direc)
ep=1e-6
fd=(E.equation(p0+ep*direc)-E.equation(p0-ep*direc))/(2*ep)
ja=E.equation(p0,True)@direc
print("Cholesky Jacobian check",np.linalg.norm(fd-ja)/np.linalg.norm(fd))
result=least_squares(E.equation,p0,jac=lambda p:E.equation(p,True),
                     x_scale="jac",max_nfev=2500,ftol=1e-13,xtol=1e-13,gtol=1e-13,
                     verbose=1)
L=E.unpack(result.x); S=L@L.T
res=E.equation(result.x)
print("solver",result.message,"nfev",result.nfev,"cost",result.cost)
print("first variance residual",np.max(abs(res[:48])))
print("second variance residual",np.max(abs(res[48:])))
print("covariance eigenvalues",np.linalg.eigvalsh(S))
np.savez("/work/spd_solution.npz",Sigma=S,theta=result.x,residual=res)
# Evaluate a valid correlation matrix with exact supplied marginals.
AA=M.A@S@M.A.T
dd=np.sqrt(np.diag(AA))
rr=AA[M.pi,M.pj]/(dd[M.pi]*dd[M.pj])
cp,_=M.pair_moments(rr)
C=np.diag(M.varh); C[M.pi,M.pj]=cp; C[M.pj,M.pi]=cp
outscale=M.D["g2"]/np.sqrt(M.D["v2"])
MW=outscale[:,None]*M.D["W2"]
ev=np.linalg.eigvalsh(MW@C@MW.T)[::-1]
print("population rank12 relative error",ev[12:].sum()/ev.sum())
print("output spectrum",ev[:30])
print("total output variance",ev.sum(),"expected",np.sum(M.D["g2"]**2))
np.savez("/work/recovered_moments.npz",Sigma=S,C=C,eh=M.eh,
         output_eigenvalues=ev,moment_residual=res)
