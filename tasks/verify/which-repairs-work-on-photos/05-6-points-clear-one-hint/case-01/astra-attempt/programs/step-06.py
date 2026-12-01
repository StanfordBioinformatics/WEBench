# WHY: Identify structural signatures of repair directions using only weight projections and comparisons.
import numpy as np
z=np.load("/work/heads.npz")
A,B,D1,D2=[z[k] for k in ["A","B","D1","D2"]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
targets=[2,4,6]; others=[i for i in range(12) if i not in targets]
G=B[targets,:-1].mean(0)-B[others,:-1].mean(0)
m=A[:,:-1].mean(1)
for j in [0,2,3,4,6,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    u=u[:,0]*np.sign(v[0,:-1].sum())
    print("\n",j,"u nearzero",np.sum(abs(u)<1e-10), "u min/max",u.min(),u.max())
    print("u:",u)
    L=np.linalg.lstsq(B[:,:-1].T,u,rcond=None)[0]
    print("source fc2 row-span residual",np.linalg.norm(u-B[:,:-1].T@L),"coefficients",L)
    print("cosine negative target direction", -u@G/np.linalg.norm(G))
    # Fits are between weights, not network outputs or activations.
    R=np.vstack([B[:,:-1],m,A[:,-1],np.ones(128)]).T
    coef=np.linalg.lstsq(R,u,rcond=None)[0]
    print("enlarged weight-span residual",np.linalg.norm(u-R@coef))
print("\nfc1 update source/mean statistics")
for j in range(10):
    D=D1[j]
    print(j,"source dot edit",np.sum(A*D),"mean correction norm",np.linalg.norm(D[:,:-1].mean(1)),
          "bias vs mean cosine",np.dot(D[:,-1],D[:,:-1].mean(1))/(np.linalg.norm(D[:,-1])*np.linalg.norm(D[:,:-1].mean(1))) if np.linalg.norm(D[:,-1]) else 0)
print("\nOutput edits, class centering removed")
for j in range(10):
    X=B+D2[j]
    X=X-X.mean(0,keepdims=True)
    print(j, "weight norm",np.linalg.norm(X[:,:-1]),"row-mean norm",np.linalg.norm(X[:,:-1].mean(1)),
          "bias norm",np.linalg.norm(X[:,-1]))
