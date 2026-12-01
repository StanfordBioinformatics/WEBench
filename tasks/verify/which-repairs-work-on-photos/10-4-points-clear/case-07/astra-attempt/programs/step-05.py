# WHY: Fit algebraic transformations between weight tensors, not network behavior or examples.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
M=W['mislabel_matrix']
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
for j in [0,1,3,4,7,8]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    av=A@v[0]
    print("cand",j,"u cos Av",u[:,0]@av/np.linalg.norm(av),
          "right projection coefficient",-(u[:,0]@av)/s[0],
          "Av norm",np.linalg.norm(av))
    T=e@np.linalg.pinv(B)
    print("D2 rowspace B fractional residual",np.linalg.norm(e-T@B)/np.linalg.norm(e))
    # Bias and uniform direction added to source rowspace.
    Q=np.vstack([B, np.ones(129),np.eye(129)[-1]])
    T2=e@np.linalg.pinv(Q)
    print("D2 rowspace [B,ones,bias] fractional residual",np.linalg.norm(e-T2@Q)/np.linalg.norm(e))
    if j in [3,8]:
        print("D2 algebraic coeffs in [B,ones,bias]\n",T2)
    print("D1 right projection into A rowspace residual",np.linalg.norm(v[0]-v[0]@np.linalg.pinv(A)@A))
print("cand1-to-2 D2 difference at D1 scale")
print(np.round(D[1][1]-D[2][1]/1.5125,7))
