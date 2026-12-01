# WHY: Construct and inspect a head-nullspace drift cancellation using only frozen-weight products.
import numpy as np
z=np.load("/work/original.npz"); q=np.load("/work/padding_contractions.npz")
W=z["fc2_w"]; H=W-W.mean(axis=0); F=z["fc1_w"]; V=q["V6"]
leak=.25
Js=[]; Gs=[]; Ds=[]
for j in [0,1]:
    p1=np.where(H[j]>=0,1.,leak)
    d6=(H[j]*p1)@F
    p6=np.where(d6>=0,1.,leak)
    d5=(d6*p6)@V
    p5=np.where(d5>=0,1.,leak)
    J=(p1[:,None]*F)@((p6[:,None]*V)*p5[None,:])
    G=H[j]@J
    D=J@G
    Js.append(J); Gs.append(G); Ds.append(D)
J=np.stack(Js); G=np.stack(Gs); D=np.column_stack(Ds)
D=D/np.linalg.norm(D,axis=0)
Q=np.linalg.svd(W,full_matrices=False)[2].T
P=np.eye(128)-Q@Q.T
N=P@D
print("drift fractions outside head row space",np.sum(N*N,axis=0))
print("null drift Gram",np.round(N.T@N,4))
print("original response to directions",np.round(H[[0,1]]@D,4))
for lam in [0,.01,.05,.1,.25,.5,1]:
    dW=-(H[[0,1]]@D)@np.linalg.solve(N.T@N+lam*np.eye(2),N.T)
    print("ridge",lam,
          "relative edit norms",np.round(np.linalg.norm(dW,axis=1)/np.linalg.norm(W[[0,1]],axis=1),4),
          "remaining directional responses",np.round((H[[0,1]]+dW)@D,4),
          "row-space leakage",float(np.linalg.norm(dW@W.T)))
np.savez("/work/nullspace_repair_design.npz",J=J,G=G,D=D,N=N,P=P)
