# WHY: Analyze edit geometry against supplied head weights; no input or activation is evaluated.
import numpy as np
F=np.asarray(W['fc2_w']); A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b'])
targets=[17,13,2,7,18,4,0,12,14,8]
print("fc1 biases",np.round(b,4))
print("fc1 row positive counts",np.sum(A>0,axis=1))
print("fc1 singular values",np.round(np.linalg.svd(A,compute_uv=False),5))
dead=np.where((A.max(axis=1)<=0)&(b<=0))[0]
print("provably dead head units",dead)
print("fc2 column norms",np.round(np.linalg.norm(F,axis=0),3))
for j,c in enumerate(targets):
    D=np.asarray(W[f'edit{j}_dw'])
    print("\nEDIT",j,"target",c)
    for k in np.where(np.linalg.norm(D,axis=1)>0)[0]:
        d=D[k]
        coef=np.linalg.lstsq(F.T,d,rcond=None)[0]
        residual=np.linalg.norm(d-coef@F)/np.linalg.norm(d)
        print("row",k,"fc2 projection residual",residual,
              "coefs",np.round(coef,3))
        print("top units",[(int(i),round(float(d[i]),4)) for i in np.argsort(abs(d))[-12:]])
        q=A.T@d
        print("d@fc1 range/mean/norm",q.min(),q.max(),q.mean(),np.linalg.norm(q),
              "d@fc1_b",d@b)
