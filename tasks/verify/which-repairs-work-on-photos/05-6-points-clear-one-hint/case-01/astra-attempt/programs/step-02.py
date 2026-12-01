# WHY: Compare candidate weight edits algebraically, without evaluating any network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.column_stack((W["fc1_w"],W["fc1_b"]))
B=np.column_stack((W["fc2_w"],W["fc2_b"]))
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
for name,Ds in [("fc1",D1),("fc2",D2),("fc2 weights only",D2[:,:,:-1])]:
    flat=Ds.reshape(10,-1); n=np.linalg.norm(flat,axis=1)
    print("\n",name,"cosine:\n",flat@flat.T/n[:,None]/n[None,:])
    print("singular values:")
    for j,D in enumerate(Ds):
        print(j,np.linalg.svd(D,compute_uv=False)[:13])
print("\nsource fc2 biases:",B[:,-1])
print("\nfc1 means versus source: slope, residual norm, min/max final mean, centered-edit projection on centered source")
m=A[:,:-1].mean(1); C=A[:,:-1]-m[:,None]
for j,D in enumerate(D1):
    dm=D[:,:-1].mean(1)
    dc=D[:,:-1]-dm[:,None]
    s=dm@m/(m@m)
    print(j, s, np.linalg.norm(dm-s*m), (m+dm).min(), (m+dm).max(), np.sum(dc*C)/np.sum(C*C))
print("\nfc2 edited rows: edit-weight norms, mean changes")
for j,D in enumerate(D2):
    print(j, np.linalg.norm(D[:,:-1],axis=1),D[:,:-1].mean(axis=1))
np.savez("/work/heads.npz",A=A,B=B,D1=D1,D2=D2)
