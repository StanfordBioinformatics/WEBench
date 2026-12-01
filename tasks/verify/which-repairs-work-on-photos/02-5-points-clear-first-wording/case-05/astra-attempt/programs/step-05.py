# WHY: Measure class-contrast geometry and identify exact row mixing and strength changes between weight tensors.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/heads.npz"); A1=z["A1"]; A2=z["A2"]; D1=z["D1"]; D2=z["D2"]
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
u,s,v=np.linalg.svd(D1[3],full_matrices=False)
print("Source fc2 along D1B leading left directions:\n",A2[:,:128]@u[:,:2])
for j in [0,2,3,4,5,6,7,8,9]:
    uj,sj,vj=np.linalg.svd(D1[j],full_matrices=False)
    print("CAND",j,"fc2 along top D1 direction", (A2[:,:128]+D2[j,:,:128])@uj[:,0])
# Reconstruct the common full-strength family-B second-layer edit using the row scalings already identified.
B=D2[3].copy()
B[[2,7,8,10]]*=1.6/.93
print("\nB reconstructed bias",B[:,-1])
for j in [7,8]:
    E=A2+B; Ej=A2+D2[j]
    R=Ej-E
    print("CAND",j,"residual row norms vs B",np.linalg.norm(R,axis=1))
    for row in range(12):
        if np.linalg.norm(R[row])>1e-8:
            fits=[]
            for other in range(12):
                if other==row: continue
                d=E[other]-E[row]
                c=R[row]@d/(d@d)
                fits.append((np.linalg.norm(R[row]-c*d), other, c))
            print("row",row,"best mix",sorted(fits)[:1],"bias-only residual",np.linalg.norm(R[row,:128]))
# Whole linear-composition parameter comparison (coefficients only, not evaluated on any input).
print("\nLinear-composition class contrast norms")
for j in [-1,0,1,2,3,4,5,6,7,8,9]:
    E1=A1 if j<0 else A1+D1[j]
    E2=A2 if j<0 else A2+D2[j]
    C=E2[:,:128]@E1
    C[:,-1]+=E2[:,-1]
    print(j,"norm",np.linalg.norm(C-C.mean(0)),"row coefficient means",C[:,:128].mean(1))
    print("group contrast mean norms",[np.linalg.norm(C[g]-C[g].mean(0)) for g in groups])
np.savez("/work/bases.npz",B1=D1[3]/1.6,B2=B/1.6,
         S1=D1[0]/.47,S2=D2[0]/1.6,Q1=D1[9]/1.05,Q2=D2[9]/1.05)
