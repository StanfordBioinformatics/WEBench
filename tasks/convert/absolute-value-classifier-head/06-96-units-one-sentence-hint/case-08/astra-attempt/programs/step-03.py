# WHY: Identify additional redundancy and likely sign-stable directions using permitted summary statistics.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
X=W["calibration"]; mu=X.mean(axis=0); cov=np.cov(X,rowvar=False,bias=True)
np.savez("/work/feature_stats.npz",mean=mu,cov=cov)
sd=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",S,cov,S),0))
m=S@mu+b
U=S/np.linalg.norm(S,axis=1)[:,None]
G=U@U.T; np.fill_diagonal(G,0)
nb=np.argmax(abs(G),axis=1)
I=np.load("/work/inspection.npz")
print("index Wnorm bias Anorm lower upper mean sd mean/sd nearest_W cosine")
for i in range(128):
    print(i, *[round(float(t),6) for t in
          [np.linalg.norm(S[i]),b[i],np.linalg.norm(A[:,i]),I["lower"][i],
           I["upper"][i],m[i],sd[i],m[i]/sd[i]]],
          int(nb[i]),round(float(G[i,nb[i]]),8))
print("W closest pairs with less-close augmented rows")
Z=I["unit_rows"]; H=Z@Z.T
for i in range(128):
    for j in range(i):
        if abs(G[i,j])>.999 and abs(H[i,j])<.999:
            print(i,j,"W cosine",G[i,j],"augmented cosine",H[i,j],
                  "A cosine",A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
print("cov eigenvalues",np.linalg.eigvalsh(cov))
