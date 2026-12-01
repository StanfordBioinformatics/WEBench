# WHY: Test weight-only signatures of common-mode fc1 drift and estimate group amplification using head-weight moments.
import numpy as np
D=np.load("/work/head_original.npz"); A=D["A"]; B=D["B"]
M=[[0,3,6],[7,8,10],[4,9,11]]; T=[1,2,5]
mm=np.stack([B[g].mean(0) for g in M]); tt=B[T]
d=(tt.mean(0)-mm.mean(0))[:128]
q=d-d.mean()
r=q@A/(q@q)
base=A.mean(0)-d.mean()*r
np.set_printoptions(precision=5,suppress=True,linewidth=180)
print("A mean row sum / bias",A[:,:128].sum(1).mean(),A[:,-1].mean())
print("Common regression coefficient: norm, sum, bias",np.linalg.norm(r),r[:128].sum(),r[-1])
print("Common regression coefficient weight quantiles",np.quantile(r[:128],[0,.1,.25,.5,.75,.9,1]))
print("Fraction positive coefficients",np.mean(r[:128]>0))
print("Mean row estimated without correlation: weight sum / bias",base[:128].sum(),base[-1])
print("Rank-one fitted component norm",np.linalg.norm(d)*np.linalg.norm(r))
print("fc1 row sum / bias correlation",np.corrcoef(A[:,:128].sum(1),A[:,-1])[0,1])
print("fc1 d alignment",np.linalg.norm(d@A)/np.linalg.norm(d))
print("d@A quantiles",np.quantile(d@A[:,:128],[0,.1,.25,.5,.75,.9,1]))
print("d@A positive fraction",np.mean(d@A[:,:128]>0))
# A moment model: a shared group component plus four exchangeable class residuals.
F=np.concatenate([B[g]-B[g].mean(0) for g in M])
C=mm-mm.mean(0); Z=tt-tt.mean(0)
rho=np.sum(F*F)/8
c2=np.sum(C*C)/3-(2/27)*rho
cross=np.sum(Z*C)/3
t2=np.sum(Z*Z)/3
print("Class residual energy rho / group energy",rho,c2)
# cross = a*c2 - (2/9)*b*rho; t2 = a*a*c2 + (2/3)*b*b*rho.
k=2*rho/9
co=[k*k/c2+2*rho/3,2*cross*k/c2,cross*cross/c2-t2]
roots=np.roots(co)
print("Moment roots for residual gain",roots)
for b in roots:
    if np.isreal(b) and b>0:
        a=(cross+k*b)/c2
        lam=4/(a+3*b); mu=1-lam*a
        print("Estimated target group gain / residual gain",a,b)
        print("Inverse target map: lambda*T + mu*C",lam,mu)
# Compare the groups' fc1-aligned components without any forward pass.
U,s,VT=np.linalg.svd(A,full_matrices=False)
print("Top 12 fc1 modes: [singular value, target projections, missing-centroid projections]")
for k in range(12):
    print(k,float(s[k]),Z[:,:128]@U[:,k],C[:,:128]@U[:,k])
