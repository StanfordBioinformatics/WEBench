# WHY: Recover local input-moment information algebraically from supplied weights and BN statistics.
import numpy as np
S=np.load("/work/source_weights.npz")
A=S["conv1_w"].reshape(96,12)
v=S["bn1_var"]
mu=S["bn1_mean"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
D=np.array([A[:,i]*A[:,j]*(1 if i==j else 2) for i,j in pairs]).T
z,res,rank,sv=np.linalg.lstsq(D,v,rcond=None)
C=np.zeros((12,12))
for t,(i,j) in zip(z,pairs): C[i,j]=C[j,i]=t
m=np.linalg.lstsq(A,mu,rcond=None)[0]
m3=np.linalg.lstsq(A.reshape(96,3,4).sum(axis=2),mu,rcond=None)[0]
print("full covariance design rank / condition", rank,sv[0]/sv[-1])
print("full covariance eigenvalues",np.linalg.eigvalsh(C))
print("full fit residual relative",np.linalg.norm(D@z-v)/np.linalg.norm(v))
print("unconstrained means",m.reshape(3,4))
print("uniform RGB means",m3)
print("mean residual (full, uniform)",np.linalg.norm(A@m-mu)/np.linalg.norm(mu),
      np.linalg.norm(A@np.repeat(m3,4)-mu)/np.linalg.norm(mu))
print("covariance diagonal by channel and site",np.diag(C).reshape(3,4))
print("same-site RGB covariance", sum(C[np.ix_([s,4+s,8+s],[s,4+s,8+s])] for s in range(4))/4)

# Stationary, reflection-symmetric covariance: same site, horizontal, vertical, diagonal.
basis=[]
labels=[]
pos=[(i//2,i%2) for i in range(4)]
for dr,dc in [(0,0),(0,1),(1,0),(1,1)]:
    for c in range(3):
        for d in range(c,3):
            B=np.zeros((12,12))
            for s in range(4):
                for t in range(4):
                    if (abs(pos[s][0]-pos[t][0]),abs(pos[s][1]-pos[t][1])) == (dr,dc):
                        B[c*4+s,d*4+t]=1
                        B[d*4+t,c*4+s]=1
            basis.append(B);labels.append((dr,dc,c,d))
basis=np.array(basis)
Ds=np.einsum("oi,kij,oj->ok",A,basis,A)
zs=np.linalg.lstsq(Ds,v,rcond=None)[0]
Cs=np.einsum("k,kij->ij",zs,basis)
print("structured covariance eigenvalues",np.linalg.eigvalsh(Cs))
print("structured relative residual",np.linalg.norm(Ds@zs-v)/np.linalg.norm(v))
for b in range(4):
    T=np.zeros((3,3))
    for k in range(b*6,(b+1)*6):
        _,_,c,d=labels[k]; T[c,d]=T[d,c]=zs[k]
    print("offset",labels[b*6][:2], "\n",T)
np.savez("/work/moment_diagnostics.npz", covariance_full=C, covariance_struct=Cs,
         mean_full=m, mean_rgb=m3, basis=basis, design=Ds, coefficients=zs)
