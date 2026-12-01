# WHY: Compute algebraic contractions of incoming/outgoing weight tensors; these are weight diagnostics, not evaluations on examples.
import numpy as np
A=np.load("/work/folded.npz")
K,F=A["K"],A["F"]
gamma=W["bn6_gamma"]
N=K/np.linalg.norm(K,axis=1)[:,None]
G=N@N.T
H=F*gamma[None,:]
for label,H0 in [("fc1",H),("fc2 centered", (W["fc2_w"]-W["fc2_w"].mean(0))@H)]:
    C1=H0@G@H0.T
    C2=H0@(G*G)@H0.T
    C4=H0@(G**4)@H0.T
    print(label,"tensor squared norms degrees 1,2,4:",np.trace(C1),np.trace(C2),np.trace(C4))
    vals=np.linalg.eigvalsh(C2)[::-1]
    print("degree-2 output spectrum",vals[:15])
mean=N.mean(0)
print("normalized-kernel mean norm",np.linalg.norm(mean))
print("cosine to mean quantiles",np.quantile(N@(mean/np.linalg.norm(mean)),[0,.1,.25,.5,.75,.9,1]))
print("F gamma sum norm",np.linalg.norm(H.sum(1)))
# Examine pooling and downstream-weighted matrix approximation errors.
B=np.load("/work/analysis.npz")["B"]
O=W["fc2_w"]-W["fc2_w"].mean(0)
d=np.sqrt(np.sum(O*O,axis=0))
for label,d0 in [("unweighted",np.ones(128)),("outgoing norm",d)]:
    U,s,Vt=np.linalg.svd(d0[:,None]*B,full_matrices=False)
    Q=U[:,:12]/d0[:,None]
    P=Q@(U[:,:12].T*d0[None,:])
    E=B-P@B
    print(label,"rank12 energy",1-(s[12:]**2).sum()/(s*s).sum(),
          "relative F error",np.linalg.norm(E)/np.linalg.norm(B),
          "relative fc2 product error",np.linalg.norm(O@E)/np.linalg.norm(O@B))
np.savez("/work/weight_diagnostics.npz", G=G, H=H)
