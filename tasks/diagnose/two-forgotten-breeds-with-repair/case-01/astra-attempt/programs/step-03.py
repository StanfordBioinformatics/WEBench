# WHY: Analyze adjacent-layer Gram matrices and parameter-space bias/kernel relationships.
import numpy as np
from scipy.optimize import nnls
Z=np.load("/work/source_weights.npz"); D=np.load("/work/directions.npz")
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=Z["conv5_w"].reshape(128,96,7)
B=Z["conv6_w"][:,:,:,0]
F2=D["F2"]; F1=Z["fc1_w"]; D5=D["D5"]; D6=D["D6"]
G5=np.einsum("ois,pis->op",A,A)
G6=np.einsum("ois,ojs->ij",B,B)
R5=G5/np.sqrt(np.outer(np.diag(G5),np.diag(G5)))
R6=G6/np.sqrt(np.outer(np.diag(G6),np.diag(G6)))
ix=np.triu_indices(128,1)
print("Gram/correlation alignments",np.corrcoef(G5[ix],G6[ix])[0,1],np.corrcoef(R5[ix],R6[ix])[0,1])
for label,G in [("G5",G5),("G6",G6),("R5",R5),("R6",R6)]:
    Q=D5 / np.linalg.norm(D5,axis=1,keepdims=True)
    if label.startswith("R"):
        Q=D5*np.sqrt(np.diag(G5))[None,:]; Q/=np.linalg.norm(Q,axis=1,keepdims=True)
    print(label, np.einsum("jc,cd,jd->j",Q,G,Q))
print("full conv5 directional gain",np.linalg.norm(D5@A.reshape(128,-1),axis=1)/np.linalg.norm(D5,axis=1))
for lname in ["conv3","conv4","conv5","conv6"]:
    K=Z[lname+"_w"]; b=Z[lname+"_b"]
    S=K.sum((2,3))
    print(lname,"b~rowmean corr",np.corrcoef(b,S.mean(1))[0,1])
    if lname in ["conv5","conv6"]:
        U,s,Vt=np.linalg.svd(S,full_matrices=False)
        proj=D5 if lname=="conv5" else D6
        for frac in [0.01,0.1,0.3,1,3,10]:
            lam=frac*np.mean(s*s)
            coef=Vt.T@((s/(s*s+lam))*(U.T@(-b)))
            residual=b+S@coef
            print(lname,"ridge",frac,"coef mean,std",np.mean(coef),np.std(coef),
                  "rnorm",np.linalg.norm(residual),"class corr",np.round(proj@residual/np.linalg.norm(proj,axis=1)/np.std(residual),3))
        reg=.3*np.mean(s*s)
        coef=nnls(np.vstack([S,np.sqrt(reg)*np.eye(S.shape[1])]),
                  np.r_[-b,np.zeros(S.shape[1])])[0]
        residual=b+S@coef
        print(lname,"NNLS residual class projections",np.round(proj@residual/np.linalg.norm(proj,axis=1)/np.std(residual),3))
for lname, axis in [("conv5",3),("conv6",2)]:
    K=Z[lname+"_w"]
    P=np.moveaxis(K,axis,-1).reshape(-1,7)
    print(lname,"spatial covariance",P.T@P/len(P))
    print(lname,"spatial corr",np.corrcoef(P.T))
