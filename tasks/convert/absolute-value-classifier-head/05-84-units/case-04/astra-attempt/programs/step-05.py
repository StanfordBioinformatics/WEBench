# WHY: Inspect the weight-derived affine map and its low-rank structure, without running networks.
import numpy as np
D=np.load("/work/analysis.npz"); G=np.load("/work/geometry.npz")
S,b,A=W["src_W"],W["src_b"],W["src_A"]
mu,cov,R=D["mu"],D["cov"],G["R"]
z=D["mean"]/D["sd"]
active=np.flatnonzero(z>2)
inactive=np.flatnonzero(z<-1.3)
cancel=np.array([48,127,50,90,57,105,83,89])
nonlinear=np.array(sorted(set(range(128))-set(active)-set(inactive)-set(cancel)))
print("positive-summary units",active)
print("negative-summary units",inactive)
L=.5*A[:,nonlinear]@S[nonlinear] + A[:,active]@S[active]
lb=W["src_c"]+.5*A[:,nonlinear]@b[nonlinear]+A[:,active]@b[active]
for name,M in [("raw half AW",.5*A@S),
               ("adjusted L",L),("adjusted L covariance",L@R),
               ("adjusted L augmented",np.column_stack((L@R,L@mu+lb)))]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",sv)
    print("rank residual RMS:",np.sqrt(np.cumsum(sv[::-1]**2)[::-1]/12))
print("individual small weighted source row products (NOT activation measurements):")
wt=np.linalg.norm(A,axis=0)*np.sqrt(D["mean"]**2+D["sd"]**2)
for i in np.argsort(wt)[:30]:
    print(int(i),float(wt[i]),"z",float(z[i]))
np.savez("/work/partition.npz",active=active,inactive=inactive,cancel=cancel,nonlinear=nonlinear,L=L,lb=lb)
