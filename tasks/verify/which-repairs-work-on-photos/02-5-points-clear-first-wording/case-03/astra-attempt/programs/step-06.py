# WHY: Compare weight-derived repair directions, undo identifiable row mixing, and measure distance between reconstructed weight templates.
import numpy as np
H=np.load("/work/heads.npz")
A,B=H["A"],H["B"]
dirs=np.load("/work/dirs.npz")
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in [1,4,9]:
    D=H[f"A{j}"]-A
    u,s,v=np.linalg.svd(D,full_matrices=False)
    for k in [0,6]:
        q=(H[f"A{k}"]-A)@v[0]
        print("A edit",j,"comparison",k,"projected norm",np.linalg.norm(q),
              "cosine to edit left",q@u[:,0]/np.linalg.norm(q),
              "best scale",q@u[:,0]/s[0])
    for k in ["B","B0","B6","B9"]:
        rowbasis=np.linalg.svd(H[k][:,:128],full_matrices=False)[2]
        print("A",j,"left-vector squared projection on",k,np.linalg.norm(rowbasis@u[:,0])**2)
# Reconstruct the full-strength template shared by candidates 0 and 5.
T0=H["B0"].copy()
T0[groups[2]]=B[groups[2]]+(T0[groups[2]]-B[groups[2]])/0.775
T1=H["B1"].copy()
T1[groups[0]+groups[1]]=B[groups[0]+groups[1]]+(T1[groups[0]+groups[1]]-B[groups[0]+groups[1]])/0.31875
print("\nB5 mixing relative to full-strength template")
L=H["B5"]@np.linalg.pinv(T0)
print(L)
print("residual",np.linalg.norm(H["B5"]-L@T0))
print("\nB2 difference relative to full-strength template1",
      np.linalg.norm((H["B2"]-T1)[:,:128]),(H["B2"]-T1)[:,-1])
templates={"T0":T0,"T1":T1,"B6":H["B6"],"B9":H["B9"]}
for k,X in templates.items():
    print("\ntemplate",k,"norm",np.linalg.norm(X),"group row sums",[X[g,:128].sum(axis=1) for g in groups])
    for l,Y in templates.items():
        if k<l:
            L=Y[:,:128]@np.linalg.pinv(X[:,:128])
            print(k,l,"distance",np.linalg.norm(X-Y),"rowspace residual",np.linalg.norm(Y[:,:128]-L@X[:,:128]))
np.savez("/work/templates.npz",**templates)
