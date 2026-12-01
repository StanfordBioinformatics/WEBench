# WHY: Compare weight matrices and their algebraic products to an explicitly assumed rollback reference; no input or activation is evaluated.
import numpy as np
Z=np.load("/work/heads.npz")
A1,A2=Z["A1"],Z["A2"]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
def cc(A): return A-A.mean(0,keepdims=True)
def path(A,B): return B[:,:-1]@A+np.column_stack([np.zeros((12,128)),B[:,-1]])
def component_report(A,B):
    # Tensor-space comparison only.
    vals=[]
    for X,Y in [(A,B),(A[:,:-1].mean(1),B[:,:-1].mean(1)),
                (A[:,:-1]-A[:,:-1].mean(1)[:,None],B[:,:-1]-B[:,:-1].mean(1)[:,None])]:
        vals.append(np.linalg.norm(X-Y))
    return vals
for strength in (.7, .875, 1.0):
    H1=A1+Z["D1_6"]/strength
    H2=A2+Z["D2_6"]/strength
    HP=cc(path(H1,H2))
    SP=cc(path(A1,A2))
    base=np.linalg.norm(SP-HP)
    print("\nASSUMED base strength for cand6",strength)
    print("H means norm",np.linalg.norm(H1[:,:-1].mean(1)),np.linalg.norm(cc(H2)[:,:-1].mean(1)))
    print("source path discrepancy",base)
    for j in range(10):
        B1=A1+Z[f"D1_{j}"]; B2=A2+Z[f"D2_{j}"]
        P=cc(path(B1,B2))
        c=np.vdot(P,HP)/np.vdot(HP,HP)
        print(j,"fc1 diff, mean diff, centered diff",component_report(B1,H1),
              "fc2 class diff",component_report(cc(B2),cc(H2)),
              "path diff ratio",np.linalg.norm(P-HP)/base,
              "path cosine",np.vdot(P,HP)/np.linalg.norm(P)/np.linalg.norm(HP),
              "relative path mean discrepancy",np.linalg.norm((P-HP)[:,:-1].mean(1))/np.linalg.norm((SP-HP)[:,:-1].mean(1)))
