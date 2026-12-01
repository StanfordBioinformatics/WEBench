# WHY: Test algebraic relationships among weight edits and isolate candidate-specific modifications, without evaluating any network.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[Z[k] for k in ("A","B","D1","D2")]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
for kind,D in [("D1",D1),("D2",D2)]:
    for i,j in [(0,4),(3,5),(6,3),(2,9),(7,8)]:
        c=np.sum(D[i]*D[j])/np.sum(D[j]**2)
        print(kind,i,"relative to",j,"scale",c,"residual norm",np.linalg.norm(D[i]-c*D[j]))
# Compare output edits to source output-row span.
_,_,vb=np.linalg.svd(B,full_matrices=False)
for j in range(10):
    resid=D2[j]-(D2[j]@vb.T)@vb
    print("D2",j,"fraction outside source row span",np.linalg.norm(resid)/np.linalg.norm(D2[j]))
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("Leading D1 left directions dotted into source B rows\n",B[:,:128]@u[:,:2])
# Inspect rows of candidate differences, separately for weights and biases.
for i,j in [(2,9),(7,8)]:
    R=D2[i]-D2[j]
    print("Difference D2",i,j,"row weight norms",np.linalg.norm(R[:,:128],axis=1),"bias",R[:,-1])
# Candidate 9 is a scaled version of a possible undamaged output edit.
for j in [2,7,8]:
    R=D2[j]-D2[9]/0.55
    print("D2",j,"minus D2[9]/0.55: row norms",np.linalg.norm(R[:,:128],axis=1),"bias",R[:,-1])
print("Source fc1 bias norm and values",np.linalg.norm(A[:,-1]),A[:,-1])
print("fc1 edit bias norms",[np.linalg.norm(d[:,-1]) for d in D1])
