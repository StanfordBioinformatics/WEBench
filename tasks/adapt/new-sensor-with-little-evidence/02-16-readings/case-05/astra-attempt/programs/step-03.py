# WHY: Derive rotation/gain estimates from covariance eigensystems and inspect weights algebraically, without inputs or activations.
import numpy as np
s=np.load("/work/source_arrays.npz"); st=np.load("/work/statistics.npz")
C=st["C"]; S=st["S"]; m=st["m"]; mu=s["mu"]; pairs=s["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=150)
theta=[]; logs=[]
A=np.zeros((12,12))
for k,p in enumerate(pairs):
    cb=C[np.ix_(p,p)]; sb=S[np.ix_(p,p)]
    ec,vc=np.linalg.eigh(cb); es,vs=np.linalg.eigh(sb)
    tc=np.arctan2(vc[1,-1],vc[0,-1]); ts=np.arctan2(vs[1,-1],vs[0,-1])
    t=(ts-tc+np.pi/2)%np.pi-np.pi/2
    R=np.array([[np.cos(t),-np.sin(t)],[np.sin(t),np.cos(t)]])
    g=np.sqrt(np.trace(np.linalg.solve(cb,R.T@sb@R))/2)
    theta.append(t); logs.append(np.log(g))
    A[np.ix_(p,p)] = g*R
    print("pair",k,p,"source eig",ec,"deploy eig",es,"theta(deg)",t*180/np.pi,"gain",g)
print("pair theta",theta);print("log gains",logs)
print("implied beta",m-A@mu)
print("W1 singular values",np.linalg.svd(s["W1"],compute_uv=False))
print("W1 column norms",np.linalg.norm(s["W1"],axis=0))
B=s["W1"]@s["P"]
print("physical input column norms",np.linalg.norm(B,axis=0))
print("W1 biases",s["b1"])
print("W3 biases",s["b3"])
np.savez("/work/pair_estimates.npz",theta=np.asarray(theta),logg=np.asarray(logs),A=A)
