# WHY: Compare candidate head weights, biases, and group contrasts without computing any network activations.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
groups=[[0,3,4,9],[7,8,10,11],[1,2,5,6]]
P=np.zeros((12,12))
for group in groups: P[np.ix_(group,group)]=.25
Q=np.eye(12)-P
print("source b1",A[:,-1])
print("source b2",B[:,-1])
for j in range(10):
    a=A+D1[j]; b=B+D2[j]
    print("\nCAND",j)
    print("b2",b[:,-1])
    print("b2 deltas",D2[j,:,-1])
    print("row norms fc2",np.linalg.norm(b[:,:-1],axis=1))
    print("group contrast norms: new, delta",np.linalg.norm(Q@b),np.linalg.norm(Q@D2[j]))
    print("fc1 delta bias norm",np.linalg.norm(D1[j,:,-1]),"weight norm",np.linalg.norm(D1[j,:,:-1]))
    print("fc2 delta row norms",np.linalg.norm(D2[j],axis=1))
    print("fc1 top left/right singular vectors, summaries")
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    for r in range(min(2,np.count_nonzero(s>1e-7))):
        print(r,"s",s[r],"u minmaxmean",u[:,r].min(),u[:,r].max(),u[:,r].mean(),
              "v minmaxmean,bias",v[r,:-1].min(),v[r,:-1].max(),v[r,:-1].mean(),v[r,-1])
    print("fc2 delta top left singular vectors")
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print(u[:,:min(3,np.count_nonzero(s>1e-7))])
for j,k in [(0,5),(1,3),(4,9),(2,6),(7,8)]:
    print("\nPAIR",j,k)
    for tag,D in [("d1",D1),("d2",D2)]:
        scale=np.vdot(D[j],D[k])/np.vdot(D[k],D[k])
        print(tag, "scale j/k",scale,"residual",np.linalg.norm(D[j]-scale*D[k]),
             "diff sv",np.linalg.svd(D[j]-D[k],compute_uv=False)[:12])
    print("fc2 diff bias",D2[j,:,-1]-D2[k,:,-1])
    print("fc2 diff weight row norms",np.linalg.norm(D2[j,:,:-1]-D2[k,:,:-1],axis=1))
