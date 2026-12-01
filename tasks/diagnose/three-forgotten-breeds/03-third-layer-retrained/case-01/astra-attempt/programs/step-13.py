# WHY: Summarize completed EXECUTE results and compute independent weight-only class-path statistics.
import numpy as np
w=np.load("/work/weights.npz"); a=np.load("/work/algebra.npz")
ys=[]
for p in range(1,9):
    f=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",f.files) if p==1 else None
    ys.append(f["source__outputs"].reshape(16,16))
Y=np.concatenate(ys); Z=Y-Y.mean(1,keepdims=True)
P=np.exp(Y-Y.max(1,keepdims=True));P/=P.sum(1,keepdims=True)
print("unit: wins, mean probability, maximum probability, mean centered logit, maximum centered logit")
print(np.round(np.c_[np.arange(16),np.bincount(Y.argmax(1),minlength=16),P.mean(0),P.max(0),Z.mean(0),Z.max(0)],3))
H=w["fc2_w"];F=w["fc1_w"]
C=w["conv3_w"].reshape(96,-1);Cn=C/np.linalg.norm(C,axis=1,keepdims=True)
D=a["D"];Dn=a["Dn"]
G=C@C.T
print("unit: head norm, head positive norm, downstream norm, class-direction conv3 norm, inverse norm, normalized-filter norm")
print(np.round(np.c_[np.arange(16),np.linalg.norm(H,axis=1),np.linalg.norm(np.maximum(H,0),axis=1),
 np.linalg.norm(D,axis=1),np.linalg.norm(Dn@C,axis=1),
 np.sqrt(np.einsum("ij,jk,ik->i",Dn,np.linalg.inv(G),Dn)),
 np.linalg.norm(Dn@Cn,axis=1)],3))
np.savez("/work/texture_results.npz",Y=Y,P=P,Z=Z)
