# WHY: Compare pairwise covariance geometry and weight-only directional structure; no classifier evaluations.
import numpy as np
D=np.load('/work/source_arrays.npz')
P=D['P']; Q=np.linalg.inv(P); C=Q@Q.T
X=D['deploy_x']; S=np.cov(X,rowvar=False,bias=False); m=X.mean(0)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for b,ij in enumerate(D['planes'].astype(int)):
    Cb=C[np.ix_(ij,ij)]; Sb=S[np.ix_(ij,ij)]
    e,V=np.linalg.eigh(Cb); f,U=np.linalg.eigh(Sb)
    a=np.arctan2(V[1,-1],V[0,-1])
    d=np.arctan2(U[1,-1],U[0,-1])-a
    d=(d+np.pi/2)%np.pi-np.pi/2
    R=np.array([[np.cos(d),-np.sin(d)],[np.sin(d),np.cos(d)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@Cb@R.T,Sb))/2)
    print("pair", b,ij, "source eig",e,"new eig",f,"angle deg",np.degrees(d),"gain",g,
          "offset estimate",m[ij]-g*R@D['mu'][ij])
for k in ['W1','W2','W3']:
    s=np.linalg.svd(D[k],compute_uv=False)
    print(k,"singular values",s)
B=D['W3']@D['W2']@D['W1']
print("weight product singular values",np.linalg.svd(B,compute_uv=False))
print("W1 column norms",np.linalg.norm(D['W1'],axis=0))
print("W1 bias",D['b1'])
print("b2",D['b2'])
print("product column norms",np.linalg.norm(B,axis=0))
print("W3 row norms",np.linalg.norm(D['W3'],axis=1))
np.savez('/work/sensor_stats.npz',C=C,mean=m,S=S,n=np.array(len(X)),planes=D['planes'].astype(int))
