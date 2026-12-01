# WHY: Inspect per-unit box bounds, sign structure, and weight-only parallelism to identify safe reductions.
import numpy as np
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
M=np.load("/work/moments.npz"); mu=M["mu"]; sd=M["sd"]
I=np.load("/work/inspection.npz"); lower=I["lower"]; upper=I["upper"]
norm=np.linalg.norm(S,axis=1); U=S/norm[:,None]; corr=U@U.T
np.fill_diagonal(corr,0); p=np.argmax(abs(corr),axis=1)
print("i  b  mean  sd  lower  upper  ||A||  W+mass  W-mass  nearest-W")
for i in range(128):
    print(f"{i:3d} {b[i]:9.4g} {mu[i]:9.4g} {sd[i]:9.4g} {lower[i]:9.4g} {upper[i]:9.4g} "
          f"{np.linalg.norm(A[:,i]):7.4f} {np.maximum(S[i],0).sum():8.4g} "
          f"{np.maximum(-S[i],0).sum():8.4g} {p[i]:3d}:{corr[i,p[i]]: .7f}")
print("covariance eigenvalues",np.linalg.eigvalsh(M["cov"])[::-1])
