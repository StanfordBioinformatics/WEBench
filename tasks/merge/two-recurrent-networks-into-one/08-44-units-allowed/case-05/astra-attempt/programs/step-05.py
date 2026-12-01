# WHY: Compare algebraic reductions using only weight-derived covariance and matrix residuals, then freeze one design.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag, cholesky
S=np.load("/work/sources.npz"); K=np.load("/work/common_linear.npz")
M=K["M"]; B=K["B"]; b=K["b"]; D=K["D"]; P=K["P"]; mu=K["mu"]; R=K["R"]
# Fixed residual metric: attenuate reset/update gate fields, prioritize the direct readout.
metric=[]
for p in ["A","B"]:
    nc=len(np.load("/work/"+p+"_partition.npz")["core"])
    metric.extend(np.repeat([.25,.5,1.],nc))
    metric.extend([4.]*4)
metric=np.array(metric)
def covariance(A,F):
    Q=F@R[0]@F.T
    Ak=np.eye(len(A))
    for k in range(1,len(R)):
        Ak=Ak@A
        term=Ak@F@R[k]@F.T
        Q+=term+term.T
    C=solve_discrete_lyapunov(A,Q)
    return (C+C.T)/2
records=[]
for meanfac in [0.1,1.,10.,100.]:
    Pc=P+meanfac*np.outer(mu,mu)
    X=cholesky(Pc,lower=True)
    for outfactor in [1.,2.,4.,8.,16.]:
        ww=[]
        for p in ["A","B"]:
            nc=len(np.load("/work/"+p+"_partition.npz")["core"])
            ww.extend(np.repeat([.25,.5,1.],nc))
            ww.extend([outfactor]*4)
        ww=np.array(ww)
        O=solve_discrete_lyapunov(M.T,(D*ww[:,None]).T@(D*ww[:,None]))
        ev,Z=np.linalg.eigh(X.T@O@X)
        order=np.argsort(ev)[::-1]
        hsv=np.sqrt(ev[order]); Z=Z[:,order]
        T=X@Z[:,:13]@np.diag(1/np.sqrt(hsv[:13]))
        L=np.diag(np.sqrt(hsv[:13]))@Z[:,:13].T@np.linalg.inv(X)
        Mr=L@M@T; Br=L@B; br=L@b
        rho=max(abs(np.linalg.eigvals(Mr)))
        if rho>=1: continue
        AA=block_diag(M,Mr); FF=np.vstack([B,Br])
        PP=covariance(AA,FF)
        E=np.column_stack([D,-D@T])
        bias=D@mu-D@T@np.linalg.solve(np.eye(13)-Mr,br)
        Ecov=E@PP@E.T+np.outer(bias,bias)
        score=np.sum(metric**2*np.diag(Ecov))
        records.append((score,meanfac,outfactor,T,L,Mr,Br,br,Ecov,rho,bias))
records.sort(key=lambda r:r[0])
print("Weight-derived residual ranking: score, mean-direction factor, readout factor")
for rec in records:
    print("%.8f  %g  %g"%(rec[0],rec[1],rec[2]))
rec=records[0]
score,meanfac,outfactor,T,L,Mr,Br,br,Ecov,rho,bias=rec
print("SELECTED:",meanfac,outfactor,"spectral radius",rho,"projection identity error",np.linalg.norm(L@T-np.eye(13)))
off=0
for p in ["A","B"]:
    nc=len(np.load("/work/"+p+"_partition.npz")["core"])
    for g in range(3):
        sl=slice(off+g*nc,off+(g+1)*nc)
        print(p,"gate",g,"matrix-residual RMS",np.sqrt(np.trace(Ecov[sl,sl])/nc))
    sl=slice(off+3*nc,off+3*nc+4)
    fullnorm=np.trace(D[sl]@P@D[sl].T)
    print(p,"readout matrix-residual RMS",np.sqrt(np.trace(Ecov[sl,sl])),
          "relative to linear readout covariance",np.sqrt(np.trace(Ecov[sl,sl])/fullnorm),
          "bias residual",bias[sl])
    off+=3*nc+4
np.savez("/work/selected_reduction.npz",T=T,L=L,M=Mr,B=Br,b=br,score=score,
         meanfac=meanfac,outfactor=outfactor)
