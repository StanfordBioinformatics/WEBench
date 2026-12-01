# WHY: Compare correction directions and recover exact row-mixing relationships without using examples or network behavior.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D=[[W[f"cand{j}_U{l}"]@W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
inds=[1,2,4,5,8]
M=np.array([D[j][0][:,:128].mean(axis=1) for j in inds])
print("fc1 mean-step cosine similarities, candidates",inds)
print((M@M.T)/(np.linalg.norm(M,axis=1)[:,None]*np.linalg.norm(M,axis=1)[None,:]))
print("fc1 full-edit cosine similarities:")
F=np.array([D[j][0].ravel() for j in inds])
print((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]))
print("Source and repaired weight norms:")
for j in [-1]+list(range(10)):
    X,Y=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
    print(j,"fc1 norm",np.linalg.norm(X[:,:128]),"fc2 norm",np.linalg.norm(Y[:,:128]),
          "fc2 centered row norms",np.linalg.norm(Y[:,:128]-Y[:,:128].mean(axis=1,keepdims=True),axis=1))
print("\nExact weight-row transformation cand4 -> cand7:")
Y=B+D[4][1]; Z=B+D[7][1]
T=np.linalg.lstsq(Y[:,:128].T,Z[:,:128].T,rcond=None)[0].T
print(T)
print("weight residual",np.linalg.norm(Z[:,:128]-T@Y[:,:128]),
      "bias residual",np.linalg.norm(Z[:,-1]-T@Y[:,-1]))
print("\nFC1 edit projections onto source fc2 row span:")
Q=np.linalg.qr(W["fc2_w"].T)[0]
for j in inds:
    d=D[j][0]
    print(j,"relative residual",np.linalg.norm(d-Q@(Q.T@d))/np.linalg.norm(d))
