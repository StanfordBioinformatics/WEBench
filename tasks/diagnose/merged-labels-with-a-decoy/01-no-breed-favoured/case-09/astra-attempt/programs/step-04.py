# WHY: Project output weights away from dominant fc1 weight directions to estimate row-wide offsets distinct from learned feature structure.
import numpy as np
D=np.load("/work/head.npz"); F,b,A,a=[D[k] for k in ["F","b","A","a"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
u,s,v=np.linalg.svd(A,full_matrices=False)
one=np.ones(128)
print("Residual-constant projection: k, residual squared norm, estimated row offsets")
for k in [0,1,2,3,4,5,6,7,8,9,10,12,16,20,24,32,48,64]:
    U=u[:,:k]
    q=one-U@(U.T@one)
    print(k,round(q@q,2),F@q/(q@q))
print("With bias included as an additional weight direction")
for k in [0,2,4,6,8,10,12,16,20,24]:
    Q=np.linalg.qr(np.column_stack([u[:,:k],a]))[0]
    q=one-Q@(Q.T@one)
    print(k,round(q@q,2),F@q/(q@q))
print("Alignment of fc2 rows with fc1 principal directions")
print(F@u[:,:12])
np.savez("/work/proj.npz",u=u,s=s,v=v)
