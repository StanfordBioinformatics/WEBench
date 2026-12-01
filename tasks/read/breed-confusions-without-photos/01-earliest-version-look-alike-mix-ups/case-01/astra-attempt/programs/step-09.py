# WHY: Fit the public cycle-covariance structures to head-weight Gram matrices only, not to examples or behavior.
import numpy as np
from scipy.optimize import minimize, nnls
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=np.array(W["fc2_w"]); H=np.array(W["fc1_w"])
U,s,Vt=np.linalg.svd(H,full_matrices=False)
print("fc1 singular values:",s[:32])
quads=[[0,3,5,6],[1,2,4,7]]
P=np.eye(4)-np.ones((4,4))/4
pairings=[[(0,1),(2,3)],[(0,2),(1,3)],[(0,3),(1,2)]]
cycles=[(0,1,2,3),(0,1,3,2),(0,2,1,3)]
models=[]
for pairs in pairings: models.append(("pairs",pairs))
for cyc in cycles: models.append(("cycle",cyc))
for label,B in [("fc2",F),("fc2_fc1",F@H)]+[(f"fc1_top{k}",F@U[:,:k]) for k in [4,8,16,32]]:
  print("\n",label)
  for q in quads:
    X=P@B[q]; C=X@X.T
    C/=np.linalg.norm(C)
    fits=[]
    for kind,pattern in models:
      def model(ms):
        T=np.zeros((4,4))
        if kind=="pairs":
          for m,(i,j) in zip(ms,pattern):
            T[i,i]=1-m;T[j,j]=1-m;T[i,j]=m;T[j,i]=m
        else:
          m=ms[0]
          for a,b in zip(pattern,pattern[1:]+pattern[:1]):
            T[a,a]=1-m;T[a,b]=m
        G=P@T.T@T@P
        A=np.column_stack([G.ravel(),P.ravel()])
        coef,_=nnls(A,C.ravel())
        err=np.linalg.norm((A@coef).reshape(4,4)-C)
        return err,coef
      size=2 if kind=="pairs" else 1
      opt=minimize(lambda z:model(z)[0]**2,np.full(size,.18),bounds=[(.12,.25)]*size,method="L-BFGS-B")
      err,coef=model(opt.x)
      desc=[tuple(q[i] for i in pair) for pair in pattern] if kind=="pairs" else tuple(q[i] for i in pattern)
      fits.append((round(err,4),kind,desc,np.round(opt.x,3).tolist(),np.round(coef,3).tolist()))
    for row in sorted(fits,key=lambda z:z[0]): print(q,row)
