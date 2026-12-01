# WHY: Measure monotonicity of weight restorations and generalized Gram geometry; no examples or activations are used.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; C=W["conv6_w"].reshape(128,-1)
un=[0,1,4,7]; affected=[2,3,5,6,8,9,10,11]; lost=[2,5,8,9,10,11]
ref=np.sort(B[un],axis=1).mean(0)
Q=B.copy()
for j in affected:
    Q[j]=ref[np.argsort(np.argsort(B[j]))]
for j in affected:
    print("row",j,"correction quantiles",np.quantile(Q[j]-B[j],[0,.1,.5,.9,1]))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("restored top11 energy", np.sum((Q@u[:,:11])**2,axis=1)/np.sum(Q*Q,axis=1))
G=C@C.T
e,R=np.linalg.eigh(G); e=e[::-1]; R=R[:,::-1]
R=R[:,:12]; e=e[:12]
H=R.T@A.T@A@R
z=np.diag(1/np.sqrt(e))
ev,O=np.linalg.eigh(z@H@z)
print("trunk subspace H/G generalized eigenvalues",ev)
print("matrix H in trunk basis\n",H)
print("trunk eigenvalues",e)
# Class directions are products of weights, not features or responses to any input.
D=(Q-Q.mean(0))@A
coef=D@R
K=R@np.diag(e)@R.T
for j in range(12):
    d=D[j]/np.linalg.norm(D[j])
    print("class",j,"H/G directional ratio",float(d@A.T@A@d/(d@G@d)),
          "trunk-top12 fraction",float(np.linalg.norm(d@R)**2))
for i,j in [(0,1),(0,4),(0,7),(1,4),(1,7),(4,7),(2,3),(2,8),(3,8),(3,10),(5,6),(5,9),(6,11),(9,11)]:
    d=D[i]-D[j]; d/=np.linalg.norm(d)
    print("contrast",i,j,"H/G",float(d@A.T@A@d/(d@G@d)))
np.savez("/work/all_affected_quantile.npz",B=Q,reference=ref)
