# WHY: Inspect the supplied weights and compare candidate edits using weight-only matrix calculations.
import numpy as np
print(type(W))
print(list(W.keys()))
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
Ds=[]; Es=[]
print("Source head norms",np.linalg.norm(A),np.linalg.norm(B))
for j in range(10):
    D=W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T
    E=W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T
    Ds.append(D); Es.append(E)
    print(j,"edit norms",np.linalg.norm(D),np.linalg.norm(E),
          "head norms",np.linalg.norm(A+D),np.linalg.norm(B+E),
          "bias norms",np.linalg.norm((A+D)[:,-1]),np.linalg.norm((B+E)[:,-1]))
Ds=np.array(Ds); Es=np.array(Es)
np.savez("/work/head_analysis.npz",A=A,B=B,D=Ds,E=Es)
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name, edits in [("fc1",Ds),("fc2",Es)]:
    flat=edits.reshape(10,-1)
    print(name,"edit cosines\n",flat@flat.T/(np.linalg.norm(flat,axis=1)[:,None]*np.linalg.norm(flat,axis=1)[None,:]))
    print(name,"edit distances\n",np.linalg.norm(flat[:,None,:]-flat[None,:,:],axis=2))
print("Mislabel matrix\n",W["mislabel_matrix"])
