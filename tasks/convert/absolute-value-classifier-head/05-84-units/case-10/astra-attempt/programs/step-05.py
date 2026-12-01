# WHY: Compare weight directions using the supplied covariance and inspect full-box bounds; no network is evaluated.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
mom=np.load("/work/moments.npz"); mu=mom["mu"]; cov=mom["cov"]
m=S@mu+b
G=S@cov@S.T
sd=np.sqrt(np.maximum(np.diag(G),0))
corr=G/(sd[:,None]*sd[None,:])
H=G+np.outer(m,m)
en=np.sqrt(np.diag(H))
cs=H/(en[:,None]*en[None,:])
T=np.column_stack((S,b)); tn=np.linalg.norm(T,axis=1)
orig=(T/tn[:,None])@(T/tn[:,None]).T
for title,Q in [("centered covariance",corr),("augmented second moment",cs)]:
    pairs=sorted([(abs(float(Q[i,j])),float(Q[i,j]),i,j,float(orig[i,j])) for i in range(128) for j in range(i) if abs(orig[i,j])<.999],reverse=True)
    print(title, "top40 nontrivial pairs")
    for v in pairs[:40]: print(v)
bounds=np.load("/work/inspection.npz")
print("smallest upper bounds",sorted(zip(bounds["upper"],range(128)))[:15])
print("largest lower bounds",sorted(zip(bounds["lower"],range(128)),reverse=True)[:15])
print("rank source weight singular values",np.linalg.svd(S,compute_uv=False))
