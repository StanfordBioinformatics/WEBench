# WHY: Compare algebraic head path coefficients and constant-row components to the
# candidate-2/3 reference; do not evaluate the head on any feature vector or image.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
AH=A+D1[2]
BH=B+D2[3]/.46875
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
def signatures(A,B):
    # Center across output rows: common logit offsets do not affect top-1.
    C=B[:,:128]-B[:,:128].mean(0,keepdims=True)
    T=C[:,:,None]*A[None,:,:]
    P=C@A
    P[:,-1]+=B[:,-1]-B[:,-1].mean()
    return T,P
TH,PH=signatures(AH,BH)
TS,PS=signatures(A,B)
baseT=np.linalg.norm(TS-TH)
baseP=np.linalg.norm(PS-PH)
basePm=np.linalg.norm((PS-PH)[:,:128].mean(1))
baseTm=np.linalg.norm((TS-TH)[:,:,:128].mean(2))
print("source errors T,P,Pmean,Tmean",baseT,baseP,basePm,baseTm)
for j in range(10):
    Aj=A+D1[j];Bj=B+D2[j]
    T,P=signatures(Aj,Bj)
    print(j,"relative path and all-active affine coefficient errors",
          np.linalg.norm(T-TH)/baseT,np.linalg.norm(P-PH)/baseP,
          "mean-direction versions",
          np.linalg.norm((T-TH)[:,:,:128].mean(2))/baseTm,
          np.linalg.norm((P-PH)[:,:128].mean(1))/basePm)
    print("  all-active bias coefficient error", np.round(P[:,-1]-PH[:,-1],3))
    print("  per-group path error", [round(np.linalg.norm((T-TH)[g])/np.linalg.norm((TS-TH)[g]),3) for g in groups])
print("reference mean step magnitudes",np.linalg.norm(D1[2,:,:128].mean(1)),np.linalg.norm((D2[3]/.46875)[:,:128].mean(1)))
