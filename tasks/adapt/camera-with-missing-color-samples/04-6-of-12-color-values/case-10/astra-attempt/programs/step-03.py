# WHY: Construct an affine camera decoder from supplied-weight moment equations,
# fold it into conv1/BN1, and inspect algebraic reconstruction-error statistics.
# No network outputs or activations are computed.
import numpy as np
mom=np.load("/work/moment_analysis.npz")
S=mom["full_cov"]
mu=mom["mean_full"]
C=np.asarray(W["conv1_w"]).reshape(96,12)
A=np.asarray(W["cam_resp"])
# Both patch vectors use (channel, row-within-cell, column-within-cell) order.
M=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        for k in range(3):
            for c in range(3):
                M[4*k+2*a+b,4*c+2*a+b]=A[a,b,k,c]
active=np.flatnonzero(np.linalg.norm(M,axis=1)>0)
B=M[active]
R=np.zeros((12,12))
R[:,active]=np.linalg.solve(B@S@B.T,B@S).T
# Standardised camera patch is M*x + d.
d=2*(M@np.ones(12)-np.ones(12))
offset=mu-R@(M@mu+d)
Cp=C@R
answer={k:np.array(val,dtype=np.float64,copy=True) for k,val in W.items() if k!="cam_resp"}
answer["conv1_w"]=Cp.reshape(96,3,2,2)
answer["bn1_mean"]=np.asarray(W["bn1_mean"])-C@offset
np.savez("/work/answer.npz",**answer)
np.savez("/work/decoder_analysis.npz",M=M,R=R,d=d,offset=offset,mu=mu,cov=S,active=active)
E=S-R@M@S
E=(E+E.T)/2
v=np.einsum("oi,ij,oj->o",C,S,C)
e=np.einsum("oi,ij,oj->o",C,E,C)
np.set_printoptions(precision=6,suppress=True,linewidth=160)
print("camera observation rank",np.linalg.matrix_rank(B))
print("observation covariance condition",np.linalg.cond(B@S@B.T))
print("decoder maximum magnitude",np.max(np.abs(R)))
print("camera consistency error",np.max(np.abs(B@R[:,active]-np.eye(len(active)))))
print("input variance retained",1-np.trace(E)/np.trace(S))
print("conv1 fraction of variance lost: percentiles",
      np.percentile(e/v,[0,10,25,50,75,90,100]))
print("BN1 gamma range",np.min(W["bn1_g"]),np.max(W["bn1_g"]))
print("BN1 beta range",np.min(W["bn1_b"]),np.max(W["bn1_b"]))
print("error covariance eigenvalues",np.linalg.eigvalsh(E))
print("new conv1 max magnitude",np.max(np.abs(Cp)))
print("new BN1 mean range",answer["bn1_mean"].min(),answer["bn1_mean"].max())
# Algebraic errors for the idealized subspace of spatially constant RGB cells.
J=np.kron(np.eye(3),np.ones((4,1)))
print("constant-color reconstruction error operator norm",np.linalg.norm((R@M-np.eye(12))@J,2))
print("saved /work/answer.npz with",len(answer),"arrays")
