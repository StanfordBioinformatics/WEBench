# WHY: Analyze pairwise covariance evidence and weight sensitivity using matrix algebra only.
import numpy as np
D=np.load("/work/source_arrays.npz")
P=D["P"]; C=np.linalg.inv(P)@np.linalg.inv(P)
X=D["deploy_x"]; mean=X.mean(0); S=np.cov(X,rowvar=False,bias=False)
planes=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
print("pair summaries: source eigenvalues, centered deployment covariance, angles (degrees)")
for b,ij in enumerate(planes):
    cb=C[np.ix_(ij,ij)]
    sb=S[np.ix_(ij,ij)]
    ev,U=np.linalg.eigh(cb); evs,V=np.linalg.eigh(sb)
    ca=np.arctan2(U[1,1],U[0,1]); sa=np.arctan2(V[1,1],V[0,1])
    angle=(sa-ca+np.pi/2)%np.pi-np.pi/2
    print(b,ij,"mu",D["mu"][ij],"new mean",mean[ij])
    print(" source",cb,"deploy",sb,sep="\n")
    print(" eigenvalues",ev,evs,"axis rotation",angle*180/np.pi,
          "trace gain",np.sqrt(np.trace(sb)/np.trace(cb)))
    directions=np.zeros((12,2)); directions[ij,:]=U*np.sqrt(ev)[None,:]
    print(" W1 norms on original pair principal directions",
          np.linalg.norm(D["W1"]@P@directions,axis=0))
L=(D["W3"]-D["W3"].mean(0))@D["W2"]@D["W1"]
print("W1 column norms",np.linalg.norm(D["W1"],axis=0))
print("linear weight-product column norms",np.linalg.norm(L,axis=0))
print("centered output weight singular values",np.linalg.svd(D["W3"]-D["W3"].mean(0),compute_uv=False))
