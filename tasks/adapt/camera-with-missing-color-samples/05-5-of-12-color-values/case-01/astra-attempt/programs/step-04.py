# WHY: Solve weight-only moment equations and analyze the camera's linear information loss.
import numpy as np
D=np.load("/work/source_arrays.npz")
S=np.load("/work/patch_statistics_initial.npz")
A=D["conv1_w"].reshape(96,12)
v=D["bn1_var"]
pairs=[(i,j) for i in range(12) for j in range(i,12)]
T=np.column_stack([(1 if i==j else 2)*A[:,i]*A[:,j] for i,j in pairs])
weights=1/(v+0.03*np.median(v))
z=np.linalg.lstsq(T*weights[:,None],v*weights,rcond=None)[0]
C=np.zeros((12,12))
for t,(i,j) in zip(z,pairs):
    C[i,j]=C[j,i]=t
print("full covariance equation rank/condition:",np.linalg.matrix_rank(T),
      np.linalg.cond(T*weights[:,None]))
print("relative RMS moment residual:",np.sqrt(np.mean(((T@z-v)*weights)**2)))
print("full covariance eigenvalues:",np.linalg.eigvalsh(C))
print("same-site RGB covariance:",C[np.ix_([0,4,8],[0,4,8])])
Q=S["Q"]
Cm=Q.T@C@Q
for s in range(4):
    ids=[s,4+s,8+s]
    print("spatial mode",s,"colour covariance:",Cm[np.ix_(ids,ids)])
M=S["M"]
live=S["live"]
N=M[live]
L=C@N.T@np.linalg.inv(N@C@N.T)
P=L@N
Ce=C-P@C
Ce=(Ce+Ce.T)/2
rat=1-np.einsum("oi,ij,oj->o",A,Ce,A)/v
print("retained per-filter variance quantiles:",np.quantile(rat,[0,.1,.25,.5,.75,.9,1]))
print("mean retained variance fraction:",rat.mean())
print("raw RGB MSE fraction:",np.trace(Ce)/np.trace(C))
print("measured-signal right inverse error:",np.max(np.abs(N@L-np.eye(5))))
print("L max abs:",np.max(np.abs(L)))
print("channel indices, retained ratios (lowest 15):",
      [(int(i),float(rat[i])) for i in np.argsort(rat)[:15]])
np.savez("/work/patch_statistics.npz",C=C,mu=S["mu12"],M=M,live=live,
         L=L,P=P,Ce=Ce,retained=rat)
