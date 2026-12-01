# WHY: Identify shared weight-edit mechanisms, rank-one directions, and class-specific changes using only tensor algebra.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
H=np.load("/work/heads.npz")
A,B,D1,D2=[H[k] for k in ["A","B","D1","D2"]]
print("Source fc2 row means:", B[:,:128].mean(axis=1))
print("Source fc2 row norms:", np.linalg.norm(B,axis=1))
print("Source fc2 biases:", B[:,-1])
print("Source fc1 bias range:", A[:,-1].min(),A[:,-1].max())
for i in range(10):
    print("\nCAND",i)
    print("D2 row norms:",np.linalg.norm(D2[i],axis=1))
    print("D2 row means:",D2[i,:,:128].mean(axis=1))
    print("D2 row-bias:",D2[i,:,-1])
    u,s,vt=np.linalg.svd(D1[i],full_matrices=False)
    print("D1 left top dir: mean/min/max",u[:,0].mean(),u[:,0].min(),u[:,0].max())
    print("D1 right top dir: mean/min/max/bias",vt[0,:128].mean(),vt[0,:128].min(),vt[0,:128].max(),vt[0,-1])
    print("D1 dot A relative", np.vdot(D1[i],A)/np.vdot(A,A))
    print("D1 bias norm",np.linalg.norm(D1[i,:,-1]),"head norm", np.linalg.norm(A+D1[i]))
    print("D2 dot B relative",np.vdot(D2[i],B)/np.vdot(B,B))
for x,y in [(9,0),(1,4),(3,2),(6,5),(8,7)]:
    for name,D in [("D1",D1),("D2",D2)]:
        ratio=np.vdot(D[x],D[y])/np.vdot(D[y],D[y])
        R=D[x]-ratio*D[y]
        print(name,x,"~",ratio,"*",y,"resid",np.linalg.norm(R))
