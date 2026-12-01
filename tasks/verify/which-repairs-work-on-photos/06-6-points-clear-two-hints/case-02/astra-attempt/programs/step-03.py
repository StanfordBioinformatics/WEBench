# WHY: Compare weight-edit families and quantify how each changes the source row means.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
Z = np.load("/work/head_edits.npz")
A, B = Z["A"], Z["B"]
for k, S in [(1,A),(2,B)]:
    R = S[:,:-1]
    m = R.mean(1)
    D = [Z[f"D{k}_{j}"] for j in range(10)]
    print("\nLAYER", k)
    print("source row means:", m)
    print("j: mean-step/source coefficient, cosine to -source mean, remaining mean norm, centered edit norm, bias edit norm")
    for j, E in enumerate(D):
        dm = E[:,:-1].mean(1)
        coef = -np.dot(dm,m)/np.dot(m,m)
        cos = -np.dot(dm,m)/(np.linalg.norm(dm)*np.linalg.norm(m))
        print(j, np.round([coef, cos, np.linalg.norm(m+dm),
                          np.linalg.norm(E[:,:-1]-dm[:,None]), np.linalg.norm(E[:,-1])],6))
        if k==2:
            print(" repaired means:", (R+E[:,:-1]).mean(1))
            print(" repaired bias: ", S[:,-1]+E[:,-1])
    F = np.array([E[:,:-1].ravel() for E in D])
    norms=np.linalg.norm(F,axis=1)
    print("Weight edit cosines:")
    print(F@F.T/np.outer(norms,norms))
    M = np.array([E[:,:-1].mean(1) for E in D])
    print("Mean-step cosines:")
    print(M@M.T/np.outer(np.linalg.norm(M,axis=1),np.linalg.norm(M,axis=1)))
    print("Singular values of edits:")
    for j,E in enumerate(D):
        print(j,np.linalg.svd(E,compute_uv=False)[:12])
