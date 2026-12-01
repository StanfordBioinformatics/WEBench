# WHY: Quantify destination-specific group mixing and compare it with unaffected within-suppressed contrasts, using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
m=B.mean(0); B=B-np.outer(B@m/(m@m),m)
C=B[:,:128]
groups=[[0,3,5,8],[1,2,6,7],[4,9,10,11]]; T=[3,2,10]
Z=np.zeros((12,3)); K=np.zeros((12,3))
for k,g in enumerate(groups):
    Z[g,k]=.5
    K[g,k]=-1/np.sqrt(12); K[T[k],k]=3/np.sqrt(12)
G=Z.T@C/2
print("group means gram\n",G@G.T)
for k,g in enumerate(groups):
    s=[j for j in g if j!=T[k]]
    q=G[k]
    coeff=C[g]@q/(q@q)
    residual=C[g]-coeff[:,None]*q
    print("Group",g,"group coefficients",coeff)
    print("within group norms",np.linalg.norm(C[g]-q,axis=1))
    print("group-orthogonal norms",np.linalg.norm(residual,axis=1))
    print("within S singular values",np.linalg.svd(C[s]-C[s].mean(0),compute_uv=False))
print("group mixing coefficients for rows, pseudoinverse\n",C@np.linalg.pinv(G))
D=C.T@K
Q=np.linalg.svd(C.T@(Z-Z.mean(1,keepdims=True)),full_matrices=False)[0][:,:2]
Dp=D-Q@(Q.T@D)
R=np.linalg.lstsq(Dp,A,rcond=None)[0]
print("Target-contrast regression rows: means/std/norm")
for k in range(3):
    r=R[k,:128]
    print(k,r.mean(),r.std(),np.linalg.norm(r),np.mean(r>0))
print("Target contrast regression row correlations\n",np.corrcoef(R[:,:128]))
# Six contrasts only among the suppressed classes.
N=[]
for k,g in enumerate(groups):
    s=[j for j in g if j!=T[k]]
    n1=np.zeros(12); n1[s[0]]=1/np.sqrt(2); n1[s[1]]=-1/np.sqrt(2)
    n2=np.zeros(12); n2[s[:2]]=1/np.sqrt(6); n2[s[2]]=-2/np.sqrt(6)
    N.extend([n1,n2])
N=np.array(N).T
H=C.T@N
Hp=H-Q@(Q.T@H)
Rn=np.linalg.lstsq(Hp,A,rcond=None)[0]
print("Suppressed-only regression rows: means/std/norm")
for r in Rn[:,:128]:
    print(r.mean(),r.std(),np.linalg.norm(r),np.mean(r>0))
print("Class weight-product Gram projected onto destination contrasts\n",K.T@C@A@A.T@C.T@K)
print("Destination contrast B Gram\n",K.T@C@C.T@K)
