# WHY: Recover and compare the float32 checkpoint-like output weights identified algebraically, with no network evaluations.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D=z['D1']; E=z['D2']
H2=B+E[6]/.925
np.save('/work/checkpoint_fc2.npy',H2)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("checkpoint row norms",np.linalg.norm(H2[:,:128],axis=1))
print("checkpoint row sums",H2[:,:128].sum(1))
print("checkpoint biases",H2[:,-1])
print("checkpoint norm",np.linalg.norm(H2))
for i in range(10):
    C=B+E[i]; F=A+D[i]
    print("\ncandidate",i,"distance to checkpoint B",np.linalg.norm(C-H2),
          "centered distance",np.linalg.norm((C-H2)-(C-H2).mean(0)))
    print("class row cosines",np.sum(C*H2,axis=1)/np.linalg.norm(C,axis=1)/np.linalg.norm(H2,axis=1))
    # Compare affine head matrix products purely as weight tensors, without applying them to any feature vector.
    P=C[:,:128]@F; T=H2[:,:128]@(A+D[6])
    P-=P.mean(0); T-=T.mean(0)
    print("centered weight product cosine",np.sum(P*T)/np.linalg.norm(P)/np.linalg.norm(T))
    print("effective row cosines",np.sum(P*T,axis=1)/np.linalg.norm(P,axis=1)/np.linalg.norm(T,axis=1))
# Identify whether repairs are simply scaled interpolations to that checkpoint.
Dh=H2-B
for i in [0,2,3,4,5,6,8]:
    print("\ninterpolation structure",i)
    ss=np.sum(E[i]*Dh,axis=1)/np.sum(Dh*Dh,axis=1)
    rr=np.linalg.norm(E[i]-ss[:,None]*Dh,axis=1)
    print("row scales",ss,"residual",rr)
print("\nnotable hidden unit incoming row sums and outgoing checkpoint/source class weights")
for k in [50,101,25,29,1,24,37,59,111]:
    print(k,"A row sums source/candidates",np.r_[A[k,:128].sum(),(A[None,:,:128]+D[:,:,:128])[:,k].sum(1)])
    print("source B",B[:,k],"\ncheckpoint B",H2[:,k])
