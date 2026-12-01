# WHY: Decompose edits into row-constant and centered parts; compare repair families and row alignment.
import numpy as np
from scipy.optimize import linear_sum_assignment
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
m1 = A[:,:128].mean(1)
m2 = B[:,:128].mean(1)
for j in range(10):
    print("\nCAND", j)
    for name,M,D in [("fc1",A,D1[j]),("fc2",B,D2[j])]:
        m=M[:,:128].mean(1)
        dm=D[:,:128].mean(1)
        alpha=-dm@m/(m@m)
        print(name,"mean-removal alpha",alpha,
              "relative unexplained",np.linalg.norm(dm+alpha*m)/max(np.linalg.norm(dm),1e-15),
              "edit singular values",np.linalg.svd(D,compute_uv=False)[:13])
        S=M[:,:128]-m[:,None]
        N=(M+D)[:,:128]
        N=N-N.mean(1)[:,None]
        cos=N@S.T/(np.linalg.norm(N,axis=1)[:,None]*np.linalg.norm(S,axis=1)[None,:])
        best=np.argmax(cos,axis=1)
        changed=np.where(best!=np.arange(len(best)))[0]
        print(name,"own-row cosine min/median", np.min(np.diag(cos)),np.median(np.diag(cos)),
              "best non-own matches",[(int(k),int(best[k]),round(cos[k,best[k]],4),round(cos[k,k],4)) for k in changed])
        if name=="fc2":
            print("fc2 own cosines",np.diag(cos))
    print("fc1 dm correlation with biases",np.corrcoef(D1[j,:,:128].mean(1),A[:,-1])[0,1])
print("\nPair collinearity (fit edit j = scale * edit i; residual / norm j)")
for i in range(10):
    for j in range(i+1,10):
        a=np.vdot(D1[i],D1[j])/np.vdot(D1[i],D1[i])
        r=np.linalg.norm(D1[j]-a*D1[i])/np.linalg.norm(D1[j])
        if r<0.15:
            b=np.vdot(D2[i,:,:128],D2[j,:,:128])/np.vdot(D2[i,:,:128],D2[i,:,:128])
            s=np.linalg.norm(D2[j,:,:128]-b*D2[i,:,:128])/np.linalg.norm(D2[j,:,:128])
            print(i,j,"fc1 scale",a,"resid",r,"fc2 weight scale",b,"resid",s)
