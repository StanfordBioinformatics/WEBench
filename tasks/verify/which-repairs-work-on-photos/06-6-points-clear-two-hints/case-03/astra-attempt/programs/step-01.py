# WHY: Inspect source head statistics and reconstruct candidate weight edits; no network is run.
import numpy as np
print("W type:", type(W))
print("Keys:", list(W.keys()))
for n in ["fc1_w","fc1_b","fc2_w","fc2_b","mislabel_matrix"]:
    a=np.asarray(W[n])
    print(n, a.shape, "norm",np.linalg.norm(a),"range", (a.min(),a.max()))
    if n in ["fc1_b","fc2_b","mislabel_matrix"]:
        print(a)
    else:
        m=a.mean(axis=1)
        print("row means:",m)
        print("centered norm:",np.linalg.norm(a-m[:,None]))
A1=np.column_stack([W["fc1_w"],W["fc1_b"]])
A2=np.column_stack([W["fc2_w"],W["fc2_b"]])
save={"A1":A1,"A2":A2}
for j in range(10):
    D1=np.asarray(W[f"cand{j}_U1"])@np.asarray(W[f"cand{j}_V1"]).T
    D2=np.asarray(W[f"cand{j}_U2"])@np.asarray(W[f"cand{j}_V2"]).T
    save[f"D1_{j}"]=D1
    save[f"D2_{j}"]=D2
    for k,D in [(1,D1),(2,D2)]:
        m=D[:,:128].mean(axis=1)
        print("candidate",j,"layer",k,"edit norm",np.linalg.norm(D),
              "rowmean norm",np.linalg.norm(m),"nonconstant norm",np.linalg.norm(D[:,:128]-m[:,None]),
              "bias edit norm",np.linalg.norm(D[:,-1]))
np.savez("/work/head_edits.npz",**save)
