# WHY: Fit algebraic relationships between weight tensors and characterize residual perturbations; no behavioral fitting is used.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
D5=H["D2_5"]; D6=H["D2_6"]
R=B+D5/.6875
np.set_printoptions(precision=6,suppress=True,linewidth=180)
X=np.column_stack([B.ravel(),R.ravel()])
coef=np.linalg.lstsq(X,D6.ravel(),rcond=None)[0]
E=D6-(coef[0]*B+coef[1]*R)
print("D6 = coef_source*B + coef_reference*R + residual",coef)
print("residual norm",np.linalg.norm(E),"mean/std",E.mean(),E.std())
print("residual singular values",np.linalg.svd(E,compute_uv=False))
print("residual row means",E.mean(1),"row norms",np.linalg.norm(E,axis=1))
for csrc,cref in [(-1.23,1.23),(-1.5375,1.5375),(-1.23,1.5375),(-1.23,1.6),(-1.5375,1.845)]:
    E0=D6-csrc*B-cref*R
    print(csrc,cref,"residual",np.linalg.norm(E0),"row means",E0.mean(1))
print("D6 source/reference per-row coefficients")
for i in range(12):
    Xi=np.column_stack([B[i],R[i]])
    ci=np.linalg.lstsq(Xi,D6[i],rcond=None)[0]
    print(i,ci,np.linalg.norm(D6[i]-Xi@ci))
# Compare first-layer directions at matched second-layer reference strengths.
Q=H["D1_8"]; P=H["D1_5"]
print("D1 relation")
coef1=np.linalg.lstsq(np.column_stack([A.ravel(),P.ravel()]),Q.ravel(),rcond=None)[0]
E1=Q-coef1[0]*A-coef1[1]*P
print(coef1,"residual norm",np.linalg.norm(E1),"residual singular values",np.linalg.svd(E1,compute_uv=False)[:20])
np.savez("/work/residuals.npz",coef2=coef,E2=E,coef1=coef1,E1=E1)
