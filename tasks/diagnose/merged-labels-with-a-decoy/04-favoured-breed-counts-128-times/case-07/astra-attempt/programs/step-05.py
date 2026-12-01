# WHY: Regress one weight tensor onto another, with several fixed regularizations; this uses no examples or network behavior.
import numpy as np
D=np.load("/work/weights.npz"); F=D["fc1_w"]; A=D["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for kind,X in [("full fc1",F),("fc1 with each row centered",F-F.mean(axis=1,keepdims=True))]:
    xm=X.mean(axis=0); xc=X-xm
    Y=A.T; ym=Y.mean(axis=0); yc=Y-ym
    U,s,Vt=np.linalg.svd(xc,full_matrices=False)
    print(kind)
    out=[]
    for lam in [.1,.3,1.,3.,10.]:
        B=Vt.T @ ((s/(s*s+lam))[:,None]*(U.T@yc))
        offset=ym-xm@B
        out.append(offset)
    print("classes vs ridge [.1,.3,1,3,10]")
    print(np.c_[np.arange(12),np.array(out).T])
    for k in [4,8,12,20]:
        B=Vt[:k].T@((U[:,:k].T@yc)/s[:k,None])
        print("rank",k,"offset",ym-xm@B)
print("Low fc1-norm hidden columns (32):")
ix=np.argsort(np.linalg.norm(F,axis=1))[:32]
print("indices",ix)
print(A[:,ix])
