# WHY: Compute parameter-only class-balance statistics from first-layer row norms and last-layer weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load("/work/heads.npz"); b=np.load("/work/bases.npz")
A1=z["A1"];A2=z["A2"];D1=z["D1"];D2=z["D2"]
names=["src"]+[str(j) for j in range(10)]+["Bfull","Sfull","Qfull"]
H1=[A1]+[A1+d for d in D1]+[A1+1.6*b[n+"1"] for n in ["B","S","Q"]]
H2=[A2]+[A2+d for d in D2]+[A2+1.6*b[n+"2"] for n in ["B","S","Q"]]
groups=[[0,1,3,4],[7,2,8,10],[5,6,9,11]]
for name,E1,E2 in zip(names,H1,H2):
    v=np.linalg.norm(E1,axis=1)/np.sqrt(2*np.pi)
    balance=E2[:,:128]@v+E2[:,-1]
    balance-=balance.mean()
    print(name,"balance",balance,"norm",np.linalg.norm(balance),
          "sink advantages",[balance[g[0]]-np.mean(balance[g[1:]]) for g in groups])
# Show exact strength ratios and bias damage, to retain the audit trail.
print("C2 vs Q strength1.6 bias-only damage:",
      (D2[2]-1.6*b["Q2"])[:,-1],
      "weight residual norm",np.linalg.norm((D2[2]-1.6*b["Q2"])[:,:128]))
