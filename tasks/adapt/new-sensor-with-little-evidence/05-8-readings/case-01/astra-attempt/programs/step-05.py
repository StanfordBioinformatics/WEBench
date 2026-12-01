# WHY: Construct an uncertainty-aware affine sensor correction from calibration moments.
# This is linear sensor reconstruction, not fitting to classifier outputs or activations.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
G=np.load("/work/block_posterior.npz"); Q=np.load("/work/calibration_samples.npz")
C=M["C"]; mu=D["mu"]; P=D["P"]; planes=D["planes"].astype(int)
idx,beta,w=Q["idx"],Q["beta"],Q["weight"]; gridA=G["A"]; N=len(w)
EA=np.zeros((12,12)); EC=np.zeros((12,12))
em=np.zeros(12); emm=np.zeros((12,12))
EB=np.zeros((12,12)); EBbeta=np.zeros(12)
# Also accumulate independent batch estimates to measure Monte Carlo stability.
batch_moments=[]
for lo in range(0,N,10000):
    hi=min(lo+10000,N); q=hi-lo; ww=w[lo:hi]
    A=np.zeros((q,12,12))
    for b,ix in enumerate(planes):
        a=gridA[idx[lo:hi,b]]
        for j in range(2):
            for k in range(2): A[:,ix[j],ix[k]]=a[:,j,k]
    target_mean=np.einsum("kij,j->ki",A,mu)+beta[lo:hi]
    a1=np.einsum("k,kij->ij",ww,A)
    ac=np.einsum("k,kij->ij",ww,(A@C)@A.transpose(0,2,1))
    m1=ww@target_mean
    m2=(target_mean.T*ww)@target_mean
    EA+=a1; EC+=ac; em+=m1; emm+=m2
    B=np.linalg.inv(A)
    EB+=np.einsum("k,kij->ij",ww,B)
    EBbeta+=np.einsum("k,kij,kj->i",ww,B,beta[lo:hi])
    batch_moments.append((ww.sum(),a1,ac,m1,m2))
Vmean=(emm-np.outer(em,em))
Vmean=(Vmean+Vmean.T)/2
target_cov=EC+Vmean
target_cov=(target_cov+target_cov.T)/2
L=np.linalg.solve(target_cov,EA@C).T
newP=P@L
residual=C-L@EA@C
residual=(residual+residual.T)/2
Rz=P@residual@P.T
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Estimated deployment population mean:",em)
print("Posterior uncertainty SD of that mean:",np.sqrt(np.diag(Vmean)))
print("Whitened reconstruction residual eigenvalues:",np.linalg.eigvalsh(Rz))
print("Mean whitened coordinate reconstruction MSE:",np.trace(Rz)/12)
print("New P singular values:",np.linalg.svd(newP,compute_uv=False))
# Compare two half-sample moment estimates, purely as numerical integration diagnostics.
half=[]
for bb in (batch_moments[:30],batch_moments[30:]):
    mass=sum(b[0] for b in bb)
    aa=sum(b[1] for b in bb)/mass; cc=sum(b[2] for b in bb)/mass
    mm=sum(b[3] for b in bb)/mass; ss=sum(b[4] for b in bb)/mass
    vv=cc+ss-np.outer(mm,mm)
    pp=P@np.linalg.solve(vv,aa@C).T
    half.append((mm,pp))
print("Half-sample mean difference norm:",np.linalg.norm(half[0][0]-half[1][0]))
print("Half-sample P relative difference:",np.linalg.norm(half[0][1]-half[1][1])/np.linalg.norm(newP))
out={k:np.array(D[k],dtype=np.float64,copy=True) for k in ("mu","P","W1","b1","W2","b2","W3","b3")}
out["mu"]=em.astype(np.float64)
out["P"]=newP.astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/calibration_moments.npz",EA=EA,EC=EC,mean=em,mean_cov=Vmean,
         predictive_cov=target_cov,L=L,residual_z=Rz,EB=EB,EBbeta=EBbeta)
print("Saved /work/answer.npz; all finite:",
      all(np.isfinite(a).all() for a in out.values()))
