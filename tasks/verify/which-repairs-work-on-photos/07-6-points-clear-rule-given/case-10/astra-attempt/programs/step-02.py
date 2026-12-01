# WHY: Compare weight structure and row identity without running any network.
import numpy as np
from scipy.optimize import linear_sum_assignment
z = np.load("/work/weight_analysis.npz")
A1,A2,D1,D2,R1,R2 = [z[k] for k in ["A1","A2","D1","D2","R1","R2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)

def pairdist(x):
    x=x.reshape(10,-1)
    return np.sqrt(np.maximum(0, (x*x).sum(1)[:,None]+(x*x).sum(1)[None,:]-2*x@x.T))
print("Pairwise fc1 edit distances\n",pairdist(D1))
print("Pairwise fc2 edit distances\n",pairdist(D2))
print("fc1 rowmean cosine similarities\n",
      (D1[:,:,:128].mean(2) @ D1[:,:,:128].mean(2).T) /
      np.outer(np.linalg.norm(D1[:,:,:128].mean(2),axis=1),np.linalg.norm(D1[:,:,:128].mean(2),axis=1)))
print("fc2 row-mean steps\n",D2[:,:,:128].mean(2))
print("fc2 row-centered edit norms by row\n",
      np.linalg.norm(D2[:,:,:128]-D2[:,:,:128].mean(2,keepdims=True),axis=2))

for lname, base, repairs in [("fc1",A1,R1),("fc2",A2,R2)]:
    b=base[:,:128]-base[:,:128].mean(1,keepdims=True)
    print("\n",lname,"row identity relative to centered source rows")
    for j,r in enumerate(repairs):
        t=r[:,:128]-r[:,:128].mean(1,keepdims=True)
        c=((t[:,None,:]-b[None,:,:])**2).sum(2)
        rows,cols=linear_sum_assignment(c)
        nearest=c.argmin(1)
        moved=np.flatnonzero(cols!=np.arange(len(cols)))
        print(j, "assignment moves",[(int(i),int(cols[i])) for i in moved],
              "nearest changes",[(int(i),int(nearest[i])) for i in np.flatnonzero(nearest!=np.arange(len(nearest)))],
              "identity distance",round(np.sqrt(np.trace(c)),5),
              "matched distance",round(np.sqrt(c[rows,cols].sum()),5))
print("\nfc2 candidate4/candidate7 difference row norms", np.linalg.norm(R2[4]-R2[7],axis=1))
c=((R2[4,:,None,:]-R2[7,None,:,:])**2).sum(2)
rows,cols=linear_sum_assignment(c)
print("4->7 row assignment", cols, "row distances",np.sqrt(c[rows,cols]))
