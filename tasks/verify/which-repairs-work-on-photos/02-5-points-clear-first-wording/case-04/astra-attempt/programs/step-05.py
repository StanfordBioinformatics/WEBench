# WHY: Analyze residual spectra and linear structure of the candidate updates, using only supplied weights.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=190)
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
H1=D1[4]/.6;H2=D2[4]/.6
for k,(ds,base,src) in enumerate([(D1,H1,A),(D2,H2,B)],1):
    print("\nLAYER",k)
    for j in [0,2,3,5,7,8,9]:
        des=np.column_stack([base.ravel(),src.ravel(),np.ones(base.size)])
        co=np.linalg.lstsq(des,ds[j].ravel(),rcond=None)[0]
        r=ds[j]-np.reshape(des@co,base.shape)
        print("cand",j,"coef [reference delta, source, constant]",co,"resid",np.linalg.norm(r))
        if j==2:
            print("residual singular values",np.linalg.svd(r,compute_uv=False)[:26])
    if k==1:
        U,s,V=np.linalg.svd(H1,full_matrices=False)
        print("base singular values",s[:12])
        P=U[:,:12].T@D1[2]@V[:12].T
        print("D1_2 in base singular coordinate system\n",P)
        r=D1[2]-.6*H1
        print("D1_2-.6base singular",np.linalg.svd(r,compute_uv=False)[:26])
        print("orthogonal to base rowspace",np.linalg.norm(D1[2]-D1[2]@V[:12].T@V[:12]))
        print("orthogonal to base colspace",np.linalg.norm(D1[2]-U[:,:12]@(U[:,:12].T@D1[2])))
    else:
        print("H2 row bias",H2[:,-1])
        for j in [0,2,5,7,8]:
            # Independently fit each delta row as a scaled reference delta plus source row and constant.
            print("\nper-row fit for",j)
            cs=[]
            for i in range(12):
                d=np.column_stack([H2[i,:128],B[i,:128],np.ones(128)])
                co=np.linalg.lstsq(d,D2[j,i,:128],rcond=None)[0]
                cs.append([*co,np.linalg.norm(D2[j,i,:128]-d@co)])
            print(np.array(cs))
# Check whether candidate 5's layer-2 edit lies in a simple source-derived rowspace.
for j in [5,6]:
    Q=np.vstack([B,np.ones((1,129)), np.eye(129)[-1:]])
    C=D2[j]@np.linalg.pinv(Q)
    print("D2",j,"fit to B rows, all-ones, bias-axis residual",np.linalg.norm(D2[j]-C@Q))
    print("coefficients:\n",C)
