# WHY: Compare supplied head-weight geometry, including correlations between fc1 units.
import numpy as np
D=np.load('/work/source_head.npz'); A=D['A']; b=D['b']; F=D['F']; c=D['c']
Ac=A-A.mean(0); R=D['redirect'].astype(int)
np.set_printoptions(precision=4,suppress=True,linewidth=170)
print("fc2 min/max",A.min(),A.max())
print("positive counts raw", (A>0).sum(1))
print("positive counts centered", (Ac>0).sum(1))
print("fc1 row sums", F.sum(1))
print("fc1 singular values",np.linalg.svd(F,compute_uv=False))
print("fc1 / fc2 column norm correlation",
      np.corrcoef(np.linalg.norm(F,axis=1),np.linalg.norm(Ac,axis=0))[0,1])
K=F@F.T
n=np.sqrt(np.diag(K))
rho=np.clip(K/np.outer(n,n),-1,1)
# ReLU arc-cosine kernel is a weight-only geometric kernel on incoming rows.
theta=np.arccos(rho)
Krelu=np.outer(n,n)*(np.sin(theta)+(np.pi-theta)*rho)/(2*np.pi)
Kcov=Krelu-np.outer(n,n)/(2*np.pi)
for name,G in [('Euclidean',np.eye(128)),('fc1 Gram',K),('ReLU row kernel',Krelu),('centered ReLU row kernel',Kcov)]:
    M=Ac@G@Ac.T
    cos=M/np.sqrt(np.outer(np.diag(M),np.diag(M)))
    print(name)
    for s,t in R:
        d=Ac[s]-Ac[t]
        print(s,t,"norms",np.sqrt(M[s,s]),np.sqrt(M[t,t]),"cos",cos[s,t],
              "contrast/common",np.sqrt(d@G@d)/np.sqrt((Ac[s]+Ac[t])@G@(Ac[s]+Ac[t])))
print("fc2 biases centered",b-b.mean())
