# WHY: Assess whether low conv4 alignment is robust to class-direction correlations
# and algebraic path-mask uncertainty. All quantities are computed from weights.
import numpy as np
from scipy.linalg import block_diag
W=np.load("/work/source_weights.npz")
F=W["fc2_w"]; F=F-F.mean(0)
H=W["fc1_w"]; B=W["conv6_w"].sum((2,3)); A=W["conv5_w"].sum((2,3))
S=block_diag(*[a.sum((2,3)) for a in np.split(W["conv4_w"],4)])
T=block_diag(*[a[:,:,1,1] for a in np.split(W["conv4_w"],4)])
M=F@H@B@A
M/=np.linalg.norm(M,axis=1,keepdims=True)
G=M@M.T
ev,U=np.linalg.eigh(G)
print("Class-direction Gram eigenvalues",np.round(ev,4))
for power in [0,.125,.25,.375,.5,.75,1]:
    Mt=((U*np.maximum(ev,.05)**(-power/2))@U.T)@M
    den=(Mt**2).sum(1)
    for tag,C in [("sum",S),("center",T)]:
        q=np.einsum("ij,ij->i",Mt@C,Mt)/den
        print("whitening",power,tag,np.round(q,3),"low",np.argsort(q)[:6])
for p in [1,.9,.75,.5,.25]:
    vals=[]; vals2=[]
    for j in range(16):
        V=np.outer(F[j],F[j])
        for mat in [H,B,A]:
            V=p*p*V+p*(1-p)*np.diag(np.diag(V))
            V=mat.T@V@mat
        vals.append(np.sum(V*S)/np.trace(V))
        vals2.append(np.sum(V*T)/np.trace(V))
    print("mask p",p,"sum",np.round(vals,3),"low",np.argsort(vals)[:6])
    print("mask p",p,"center",np.round(vals2,3),"low",np.argsort(vals2)[:6])
print("head norms",np.round(np.linalg.norm(F,axis=1),3))
print("signed direction norms",np.round(np.linalg.norm(F@H@B@A,axis=1),3))
