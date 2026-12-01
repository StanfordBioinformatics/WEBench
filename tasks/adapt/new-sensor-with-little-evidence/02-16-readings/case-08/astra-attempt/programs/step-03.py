# WHY: Derive initial sensor estimates from covariance ellipses and inspect weight-only structure.
import numpy as np
D=np.load('/work/source_arrays.npz')
P=D['P']; Q=np.linalg.inv(P); C=Q@Q.T
X=D['deploy_x']; S=np.cov(X,rowvar=False,bias=False); m=X.mean(0)
planes=D['planes'].astype(int); L=4*np.pi/9
np.set_printoptions(precision=6,suppress=True,linewidth=170)
angles=[]; logs=[]
for ix in planes:
    c=C[np.ix_(ix,ix)]; s=S[np.ix_(ix,ix)]
    ec,vc=np.linalg.eigh(c); es,vs=np.linalg.eigh(s)
    ac=np.arctan2(vc[1,-1],vc[0,-1])
    ass=np.arctan2(vs[1,-1],vs[0,-1])
    th=(ass-ac+np.pi/2)%np.pi-np.pi/2
    th=np.clip(th,-L,L)
    R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g=np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))/2)
    angles.append(th); logs.append(np.log(g))
    beta=m[ix]-g*R@D['mu'][ix]
    print('pair',ix,'source eig',ec,'deploy eig',es,
          'angle deg',th*180/np.pi,'gain',g,'beta',beta)
u,ss,v=np.linalg.svd(D['W1'],full_matrices=False)
print('W1 singular values',ss)
print('W1 column norms',np.linalg.norm(D['W1'],axis=0))
print('W1 first right singular vectors',v[:4])
np.savez('/work/moments.npz', C=C, S=S, m=m, angles=np.array(angles), logs=np.array(logs))
