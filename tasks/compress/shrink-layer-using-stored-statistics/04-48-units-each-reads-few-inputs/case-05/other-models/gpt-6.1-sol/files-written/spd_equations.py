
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
