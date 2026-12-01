# WHY: Compare target rows with sibling-row geometry after several analytically defined drift corrections.
import numpy as np
from scipy.linalg import null_space
D=np.load("/work/source_head.npz"); A=D["A"]; B=D["B"]
C=np.load("/work/weight_geometry.npz")["C"]
Aw=A[:,:128]
M=np.array([0,4,5,6,7,11]); P=np.array([1,2,3,8,9,10])
H=np.eye(128)-np.ones((128,128))/128
Q=np.linalg.svd(H@C,full_matrices=False)[0][:,:12]
L=np.vstack([Aw@Q,np.zeros((1,12))])
Uh=np.linalg.qr(L,mode="reduced")[0]
q=B[P].mean(0)-B[M].mean(0)
qr=q-Uh@(Uh.T@q)
np.set_printoptions(precision=4,suppress=True,linewidth=190)
for name,d in [("full",q),("trunk-residual",qr)]:
    Bx=B.copy()
    coef=((B[P]@d).mean()-B[M]@d)/(d@d)
    Bx[M]+=coef[:,None]*d
    print("\n",name,"biases",Bx[:,-1],"row means",Bx[:,:128].mean(1))
    for metric,X in [("head",Bx[:,:128]),("input-linear",Bx[:,:128]@Aw@H)]:
        X=X-X.mean(0)
        print(metric)
        for target,ids in [(1,[0,4,7]),(9,[5,6,11])]:
            S=X[ids].mean(0)
            v=np.mean(np.sum(X[ids]**2,axis=1))
            cross=(np.sum(X[ids]@X[ids].T)-3*v)/6
            current=np.dot(X[target],S)/(S@S)
            expected=cross/(S@S)
            sibling_resid=np.mean(np.sum((X[ids]-S)**2,axis=1))
            e=X[target]-current*S
            expected_var=max(v-cross*cross/(S@S),0)
            print(target,"sib variance/cross",v,cross,"regression current/exchangeable",current,expected,
                  "unique norm/expected",np.linalg.norm(e),np.sqrt(expected_var))
        print("pairwise centered target-sibling cos",
              [(t,[float(X[t]@X[c]/np.linalg.norm(X[t])/np.linalg.norm(X[c])) for c in ids])
               for t,ids in [(1,[0,4,7]),(9,[5,6,11])]])
np.savez("/work/augmented_drift.npz",Q=Q,qr=qr,q=q)
