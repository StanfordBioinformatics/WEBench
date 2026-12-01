# WHY: Construct the moment-optimal affine reconstruction of original readings and fold it into the source normalizer; no network is run.
import numpy as np
D=np.load("/work/source_arrays.npz"); M=np.load("/work/moments.npz")
T=np.load("/work/sensor_posterior.npz")
C,m=M["C"],M["m"]
v,h,lw,rep=T["v"],T["h"],T["logw"],T["rep"]
pairs=D["planes"].astype(int)
weights=np.exp(lw-lw.max()); weights/=weights.sum()

def integrate(indices):
    ww=weights[indices]; ww/=ww.sum()
    vv=v[indices]; hh=h[indices]
    EA=np.zeros((12,12)); EB=np.zeros((12,12))
    ESigma=np.zeros((12,12)); Ed=np.zeros(12); Edd=np.zeros((12,12)); Eh=np.zeros(12)
    for start in range(0,len(ww),8192):
        sl=slice(start,start+8192); w=ww[sl]; vb=vv[sl]; hb=hh[sl]; nb=len(w)
        A=np.zeros((nb,12,12)); B=np.zeros_like(A)
        for b,ij in enumerate(pairs):
            t=vb[:,b]; g=np.exp(vb[:,6+b]); c=np.cos(t); s=np.sin(t)
            i,j=ij
            A[:,i,i]=g*c; A[:,i,j]=-g*s; A[:,j,i]=g*s; A[:,j,j]=g*c
            B[:,i,i]=c/g; B[:,i,j]=s/g; B[:,j,i]=-s/g; B[:,j,j]=c/g
        d=np.einsum("nij,nj->ni",A,hb)
        EA+=np.einsum("n,nij->ij",w,A)
        EB+=np.einsum("n,nij->ij",w,B)
        ESigma+=np.einsum("n,nij->ij",w,A@C@A.transpose(0,2,1))
        Ed+=w@d; Eh+=w@hb
        Edd+=np.einsum("n,ni,nj->ij",w,d,d)
    # The true deployment mean is m - A h.
    new_mu=m-Ed
    mean_uncertainty=Edd-np.outer(Ed,Ed)
    predictive_cov=ESigma+mean_uncertainty
    # Cov(x,x') = C E[A]^T. This is an analytic moment formula, not regression on examples.
    inverse=np.linalg.solve(predictive_cov,EA@C).T
    new_P=D["P"]@inverse
    residual=np.eye(12)-new_P@EA@C@D["P"].T
    return new_mu,new_P,EA,EB,Eh,predictive_cov,mean_uncertainty,(residual+residual.T)/2

allidx=np.arange(len(weights))
new_mu,new_P,EA,EB,Eh,predictive_cov,mean_uncertainty,residual=integrate(allidx)
out={k:D[k].copy().astype(np.float64) for k in ["mu","P","W1","b1","W2","b2","W3","b3"]}
out["mu"]=new_mu.astype(np.float64)
out["P"]=new_P.astype(np.float64)
np.savez("/work/answer.npz",**out)
np.savez("/work/final_calibration_moments.npz",
         EA=EA,EB=EB,Eh=Eh,predictive_cov=predictive_cov,
         mean_uncertainty=mean_uncertainty,residual=residual)
np.set_printoptions(precision=7,suppress=True)
print("new mu:",new_mu)
print("model-based whitened reconstruction error trace:",np.trace(residual))
print("model-based reconstruction error eigenvalues:",np.linalg.eigvalsh(residual))
print("normalizer singular values:",np.linalg.svd(new_P,compute_uv=False))
rep_stats=[integrate(np.flatnonzero(rep==k)) for k in range(2)]
print("integration replicate max mu difference:",np.max(np.abs(rep_stats[0][0]-rep_stats[1][0])))
print("integration replicate relative P difference:",np.linalg.norm(rep_stats[0][1]-rep_stats[1][1])/np.linalg.norm(new_P))
for key,value in out.items():
    assert value.dtype==np.float64 and np.all(np.isfinite(value)) and np.max(np.abs(value))<=1e6
    if key not in ["mu","P"]:
        assert np.array_equal(value,D[key])
    print(key,value.shape,"max magnitude",np.max(np.abs(value)))
print("Saved /work/answer.npz; classifier layers unchanged. No accuracy test was performed.")
