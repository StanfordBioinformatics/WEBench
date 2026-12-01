# WHY: Compare transpose-based and regularized inverse-based synthesis of classifier weight directions.
# All targets and matrices are supplied weights or directions derived from them; no behavioral data are used.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=200)
F=np.array(W["fc2_w"],copy=True); F-=F.mean(0)
A={}
for i in (1,2,3,5,6):
    A[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
A[4]=np.zeros((96,96))
V=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    A[4][g*24:(g+1)*24,g*24:(g+1)*24]=V[g*24:(g+1)*24]
matrices=[np.asarray(W["fc1_w"]),A[6],A[5],np.eye(96)+.5*A[4],A[3],A[2],A[1]]
axes=np.array([[1,1,1],[1,0,-1],[-.5,1,-.5]],float).T
axes/=np.linalg.norm(axes,axis=0)
saved={}
for power in (0,.25,.5,.75,1):
    P=F.copy()
    for M in matrices:
        U,s,Vt=np.linalg.svd(M,full_matrices=False)
        # A continuous weight-only frame transformation: power 0 is the transpose product;
        # power 1 is a Tikhonov-regularized inverse synthesis.
        ridge=.1*np.max(s)**2
        t=s/(s*s+ridge)**power
        T=(U*t)@Vt
        T/=np.linalg.norm(T,2)
        P=P@T
    D=P@axes
    D/=np.maximum(D.std(0),1e-15)
    saved[str(power)]=D
    print("inverse power",power,"columns brightness, red-blue, green-magenta:\n",D)
np.savez("/work/inverse_weight_directions.npz",**saved)
