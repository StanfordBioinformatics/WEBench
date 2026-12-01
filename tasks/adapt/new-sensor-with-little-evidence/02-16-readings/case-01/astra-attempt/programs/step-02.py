# WHY: Analyze pairwise covariance geometry and weight-only sensitivity; no network is run.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/moments.npz")
C,S,m=M["C"],M["S"],M["m"]
pairs=D["planes"].astype(int)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for k,(i,j) in enumerate(pairs):
    ix=np.ix_([i,j],[i,j])
    c,s=C[ix],S[ix]
    ec,vc=np.linalg.eigh(c); es,vs=np.linalg.eigh(s)
    ac=np.arctan2(vc[1,-1],vc[0,-1])
    ass=np.arctan2(vs[1,-1],vs[0,-1])
    angle=(ass-ac+np.pi/2)%np.pi-np.pi/2
    rot=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
    g=np.sqrt(np.trace(np.linalg.solve(rot@c@rot.T,s))/2)
    print("pair",k,[i,j],"source eig",ec,"sample eig",es,
          "axis rotation(deg)",np.rad2deg(angle),"gain MLE",g,
          "trace-ratio gain",np.sqrt(np.trace(s)/np.trace(c)))
for name in ["W1","W2","W3"]:
    v=D[name]
    print(name,"singular values",np.linalg.svd(v,compute_uv=False))
    print(name,"row norms",np.linalg.norm(v,axis=1))
print("b1:",D["b1"])
print("b2:",D["b2"])
print("b3:",D["b3"])
B=D["W1"]@D["P"]
print("W1P column norms:",np.linalg.norm(B,axis=0))
print("W3W2W1 singular values:",np.linalg.svd(D["W3"]@D["W2"]@D["W1"],compute_uv=False))
print("W1 right gram:\n", D["W1"].T@D["W1"])
