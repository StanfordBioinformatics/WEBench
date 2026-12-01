# WHY: Test exact algebraic projection identities between candidate edits and source head matrices.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
us,ss,vs=np.linalg.svd(A1,full_matrices=False)
print("source fc1 singular values",ss[:15])
for j in [0,3,6,7,8,9]:
    u,s,vh=np.linalg.svd(D1[j],full_matrices=False)
    p=vh[0]
    d=D1[j]@p
    source=A1@p;healthy=H1@p;rollback=(H1-A1)@p
    print("\ncandidate",j)
    for name,x in [("source",source),("healthy",healthy),("rollback",rollback)]:
        alpha=np.dot(d,x)/np.dot(x,x)
        print(name,"scale",alpha,"relative projection residual",np.linalg.norm(d-alpha*x)/np.linalg.norm(d))
    print("nearest source right singular vector",np.argmax(np.abs(vs@p)),
          np.max(np.abs(vs@p)))
    print("nearest source left singular vector",np.argmax(np.abs(us.T@u[:,0])),
          np.max(np.abs(us.T@u[:,0])))
# Test output updates as linear operations on source output rows.
for j in [0,3,4,6,7,8,9]:
    T=np.linalg.lstsq(A2.T,D2[j].T,rcond=None)[0].T
    print("D2",j,"source row-span residual",np.linalg.norm(D2[j]-T@A2)/np.linalg.norm(D2[j]))
    if j==9:print("candidate9 exact/approx row mapping\n",T)
