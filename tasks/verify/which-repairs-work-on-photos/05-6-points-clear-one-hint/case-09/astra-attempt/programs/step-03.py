# WHY: Compare candidate weight edits, classwise offsets, and low-rank structure using weights only.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = np.column_stack([W["fc1_w"], W["fc1_b"]])
B = np.column_stack([W["fc2_w"], W["fc2_b"]])
D1 = np.array([W[f"cand{j}_U1"] @ W[f"cand{j}_V1"].T for j in range(10)])
D2 = np.array([W[f"cand{j}_U2"] @ W[f"cand{j}_V2"].T for j in range(10)])
print("mislabel",W["mislabel_matrix"])
print("source fc2 row means", B[:,:128].mean(axis=1))
print("source fc2 bias",B[:,128])
for j in range(10):
    X,Y=A+D1[j],B+D2[j]
    print("\ncandidate",j)
    print("fc2 means",Y[:,:128].mean(axis=1))
    print("fc2 bias",Y[:,128])
    for k,D,S in [(1,D1[j],A),(2,D2[j],B)]:
        u,s,v=np.linalg.svd(D,full_matrices=False)
        dm=D[:,:128].mean(axis=1); sm=S[:,:128].mean(axis=1)
        print("layer",k,"singular",s[:12],
              "mean edit proj on source",np.dot(dm,sm)/np.dot(sm,sm),
              "mean edit cosine",np.dot(dm,sm)/(np.linalg.norm(dm)*np.linalg.norm(sm)+1e-20))
for name,Ds in [("fc1",D1),("fc2",D2)]:
    F=Ds.reshape(10,-1); N=np.linalg.norm(F,axis=1)
    print("\n",name,"edit cosines\n",np.round((F@F.T)/np.outer(N,N),3))
np.savez("/work/head_analysis.npz", A=A,B=B,D1=D1,D2=D2)
