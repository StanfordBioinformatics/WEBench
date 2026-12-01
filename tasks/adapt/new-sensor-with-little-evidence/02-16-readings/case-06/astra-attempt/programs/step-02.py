# WHY: Measure pairwise covariance alignment and weight-only directional sensitivity.
# These are summary-statistic calculations, not network evaluations.
import numpy as np
D=np.load("/work/source.npz")
T=np.load("/work/stats.npz")
C,S=T["C"],T["S"]
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
J=D["W1"]@D["P"]
Jout=D["W3"]@D["W2"]@D["W1"]@D["P"]
for b,ix in enumerate(planes):
    ev,U=np.linalg.eigh(C[np.ix_(ix,ix)])
    sv,V=np.linalg.eigh(S[np.ix_(ix,ix)])
    u,v=U[:,-1],V[:,-1]
    angle=np.arctan2(v[1],v[0])-np.arctan2(u[1],u[0])
    angle=(angle+np.pi/2)%np.pi-np.pi/2
    gain=np.sqrt(np.mean(sv/ev))
    E=np.zeros((12,2)); E[ix,:]=U@np.diag(np.sqrt(ev))
    print("pair",b,ix,"C eig",ev,"S eig",sv,
          "rotation deg",angle*180/np.pi,"gain",gain)
    print("  W1 energy along minor/major:",np.sum((J@E)**2,axis=0))
    print("  weight-product energy minor/major:",np.sum((Jout@E)**2,axis=0))
print("W1 singular values",np.linalg.svd(D["W1"],compute_uv=False))
print("W1 row norms",np.linalg.norm(D["W1"],axis=1))
print("W2 singular values",np.linalg.svd(D["W2"],compute_uv=False))
