# WHY: Compare edits with source singular components and row-centering directions, without evaluating a network.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
ua,sa,va=np.linalg.svd(A,full_matrices=False)
ub,sb,vb=np.linalg.svd(B,full_matrices=False)
print("A sv",sa[:20],"\nB sv",sb)
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
for j in range(10):
    print("\nCAND",j)
    for name,M,D,u,s,v in [("fc1",A,D1[j],ua,sa,va),("fc2",B,D2[j],ub,sb,vb)]:
        C=u.T@D@v.T
        diag=np.diag(C)
        print(name,"sv-component edit coeff",diag[:12]/s[:12],
              "fraction in matched SVD components",np.linalg.norm(diag)/np.linalg.norm(D),
              "new bias range",((M+D)[:,-1].min(),(M+D)[:,-1].max()))
    dm=D1[j,:,:128].mean(1)
    mu=A[:,:128].mean(1)
    ratio=-dm/mu
    print("fc1 row-mean removal quantiles for |mean|>.01",
          np.quantile(ratio[abs(mu)>.01],[0,.1,.25,.5,.75,.9,1]),
          "mean abs residual",np.mean(abs(mu+dm)))
    for g in groups:
        N=(B+D2[j])[g,:128]
        print("group",g,"means",N.mean(1),"within-group centered mean range",np.ptp(N.mean(1)),
              "bias", (B+D2[j])[g,-1])
print("\nLargest rows of candidate7 fc1 edit")
n=np.linalg.norm(D1[7],axis=1)
print(sorted(enumerate(n),key=lambda z:-z[1])[:30])
for j in [0,1,2,3,4,5,6,7,8,9]:
    # Project each second-layer edit onto the span of source augmented rows.
    coef=np.linalg.lstsq(B.T,D2[j].T,rcond=None)[0].T
    print("CAND",j,"fc2 residual outside source row span",np.linalg.norm(D2[j]-coef@B)/np.linalg.norm(D2[j]))
    if j in [5,6,7,8,9]:
        print("fc2 source row mixing coefficients\n",coef)
