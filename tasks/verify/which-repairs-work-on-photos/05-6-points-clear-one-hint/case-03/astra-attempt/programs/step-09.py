# WHY: Compare linear weight products and class alignment; no inputs, activations, or network outputs are computed.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/head_analysis.npz"); A=[z["A1"],z["A2"]]; D=[z["D1"],z["D2"]]
R=[D[k]+A[k] for k in range(2)]
C=np.eye(12)-np.ones((12,12))/12
P=np.array([(C@R[1][j][:,:128])@R[0][j][:,:128] for j in range(10)])
# Removing the constant input direction isolates centered path geometry.
Pc=P-P.mean(axis=2,keepdims=True)
ref=Pc[2]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("j: centered path cosine to candidate2; per-class diagonal cosines; best row assignment")
for j in range(10):
    cos=Pc[j]@ref.T/(np.linalg.norm(Pc[j],axis=1)[:,None]*np.linalg.norm(ref,axis=1)[None,:])
    ii,jj=linear_sum_assignment(-cos)
    print(j,np.sum(Pc[j]*ref)/np.linalg.norm(Pc[j])/np.linalg.norm(ref))
    print("diag",np.diag(cos),"assignment",jj)
print("\nClass-centered path pairwise cosines")
flat=Pc.reshape(10,-1); flat/=np.linalg.norm(flat,axis=1,keepdims=True)
print(flat@flat.T)
# Recover the undamaged output-head reference underlying candidate4's mild 0/2 mixing.
B4=R[1][4].copy()
t=.05625
T=np.eye(12); T[0,0]=T[2,2]=1-t; T[0,2]=T[2,0]=t
Bclean=np.linalg.solve(T,B4)
T1=np.eye(12)
for a,b in [(0,10),(3,8),(5,9)]:
    T1[a,a]=T1[b,b]=.4375
    T1[a,b]=T1[b,a]=.5625
print("\nExact candidate1 output-mixing reconstruction error:",np.linalg.norm(R[1][1]-T1@Bclean))
