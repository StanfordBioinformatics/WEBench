# WHY: Compare label relationships and backwards channel projections derived solely from weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=150)
A=np.asarray(W["fc2_w"]); B=np.asarray(W["fc1_w"])
def corr(X):
    X=X-X.mean(0)
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
for name,X in [("fc2@fc1",A@B),("positive fc2 @ fc1",np.maximum(A,0)@B),
               ("fc2 @ positive fc1",A@np.maximum(B,0))]:
    print(name,"\n",corr(X))
print("fc1 row norms",np.quantile(np.linalg.norm(B,axis=1),[0,.25,.5,.75,1]))
print("fc1 column norms",np.quantile(np.linalg.norm(B,axis=0),[0,.25,.5,.75,1]))
print("attn projection",A@B@W["attn_q"])
for signmethod in ["signed","positive"]:
    D=A@B
    print("\nmethod",signmethod)
    for i in range(6,0,-1):
        K=np.asarray(W[f"conv{i}_w"]).sum((2,3))
        if signmethod=="positive": K=np.maximum(K,0)
        if i==4:
            Kfull=np.zeros((96,96))
            for g in range(4): Kfull[g*24:(g+1)*24,g*24:(g+1)*24]=K[g*24:(g+1)*24]
            K=Kfull+np.eye(96)
        D=D@K
        print("layer",i,"rownorm",np.linalg.norm(D,axis=1))
        if i==1: print("RGB directions",D)
np.savez("/work/head_geometry.npz",head=A@B)
