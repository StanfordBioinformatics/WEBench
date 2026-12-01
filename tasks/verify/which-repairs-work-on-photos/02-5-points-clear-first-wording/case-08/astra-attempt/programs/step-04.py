# WHY: Compare candidate weights with an algebraic reference formed by removing identifiable output-bias damage.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
R1=A+D1[2]
R2=B+D2[2]
R2=R2.copy()
R2[[6,11],-1]+=2.4
np.savez("/work/reference.npz",R1=R1,R2=R2)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Reference fc2 biases",R2[:,-1])
print("Reference fc2 singular values",np.linalg.svd(R2,compute_uv=False))
print("Reference fc1 row sums quantiles",np.quantile(R1[:,:-1].sum(1),[0,.1,.25,.5,.75,.9,1]))
print("Reference vs candidate3 differences by row",np.linalg.norm(R2-(B+D2[3]),axis=1))
print("Reference vs candidate3 averaged-row residual",
      np.linalg.norm((R2[8]+R2[11])/2-(B+D2[3])[8]))
def center(M): return M-M.mean(0)
def cos(X,Y): return np.sum(X*Y)/np.linalg.norm(X)/np.linalg.norm(Y)
def composed(A,B):
    return np.column_stack([B[:,:-1]@A[:,:-1], B[:,:-1]@A[:,-1]+B[:,-1]])
Cr=center(R2)
Fr=center(composed(R1,R2))
for j in [-1]+list(range(10)):
    P=A if j==-1 else A+D1[j]
    Q=B if j==-1 else B+D2[j]
    C=center(Q); F=center(composed(P,Q))
    print(j,
          "fc1 dist/cos", np.linalg.norm(P-R1),cos(P,R1),
          "fc2 centered dist/cos",np.linalg.norm(C-Cr),cos(C,Cr),
          "composition dist/cos",np.linalg.norm(F-Fr),cos(F,Fr))
    print(" row fc2 cosine",np.round(np.sum(C*Cr,1)/np.linalg.norm(C,axis=1)/np.linalg.norm(Cr,axis=1),3))
print("D1[1] vs row-mean subtraction:")
M=np.column_stack([A[:,:-1].mean(1)[:,None]*np.ones((1,128)),np.zeros(128)])
for j in [1,5]:
    t=-np.sum(D1[j]*M)/np.sum(M*M)
    print(j,t,np.linalg.norm(D1[j]+t*M))
print("Reference layer deltas:")
for j in range(10):
    for k,D,T in [(1,D1,R1-A),(2,D2,R2-B)]:
        t=np.sum(D[j]*T)/np.sum(T*T)
        print(j,k,"projection",t,"residual",np.linalg.norm(D[j]-t*T))
