# WHY: Analyze weight-only row-space changes and compare correction strengths across related candidates.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=[W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)]
D2=[W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)]
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
print("Source fc2 singular values",np.linalg.svd(B,compute_uv=False))
for j in range(10):
    # Fit only one supplied weight tensor to another.
    coef=np.linalg.lstsq(B[:,:128].T,D2[j][:,:128].T,rcond=None)[0].T
    resid=np.linalg.norm(D2[j][:,:128]-coef@B[:,:128])/np.linalg.norm(D2[j][:,:128])
    print("\nCAND",j,"fraction of fc2 update outside source row space",resid)
    if j==5:
        print("row-operation coefficients:\n",coef)
    C=B+D2[j]
    means=C[:,:128].mean(1)
    print("merged row minus other group mean", [float(means[g[0]]-means[g[1:]].mean()) for g in groups])
    contrasts=np.array([C[a,:128]-C[b,:128] for g in groups for ii,a in enumerate(g) for b in g[ii+1:]])
    oldcontrasts=np.array([B[a,:128]-B[b,:128] for g in groups for ii,a in enumerate(g) for b in g[ii+1:]])
    centered=contrasts-contrasts.mean(1,keepdims=True)
    oldcentered=oldcontrasts-oldcontrasts.mean(1,keepdims=True)
    cosine=np.sum(centered*oldcentered,1)/(np.linalg.norm(centered,axis=1)*np.linalg.norm(oldcentered,axis=1))
    print("within-group centered contrast cos min/mean",cosine.min(),cosine.mean())
    print("within-group centered contrast length ratios",
          np.linalg.norm(centered,axis=1)/np.linalg.norm(oldcentered,axis=1))
print("\nFirst-layer mean-step projection onto source output weight space")
for j in [0,3,4,8]:
    mu=D1[j][:,:128].mean(1)
    coef=np.linalg.lstsq(B[:,:128].T,mu,rcond=None)[0]
    print(j,"relative residual",np.linalg.norm(mu-B[:,:128].T@coef)/np.linalg.norm(mu),"coefficients",coef)
print("\nMean steps 0,3,4,8 per fc1 row (largest step4 rows)")
rows=np.argsort(abs(D1[4][:,:128].mean(1)))[-20:]
print(np.column_stack((rows,A[rows,:128].mean(1),*[D1[j][rows,:128].mean(1) for j in [0,3,4,8]])))
