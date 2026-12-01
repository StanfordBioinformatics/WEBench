# WHY: Construct a coupled weight-space correction and inspect its remaining group geometry.
import numpy as np
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; b=w["fc1_b"]; B=w["fc2_w"]; c=w["fc2_b"]
z=np.load("/work/subspaces.npz"); Q=z["Q"]; N=z["N"]; G=z["G"]
e=Q.sum(0)/np.sqrt(3)
y=A.mean(1); y0=y-y.mean()
draw=e@B; dm=draw.mean(); d=draw-dm
sx=y0.std(); sd=d.std()
X=np.array([y0/sx,d/sd]); C=X@X.T/128
val,R=np.linalg.eigh(C)
rho=C[0,1]
T=np.sqrt(1-rho*rho)*(R@np.diag(val**-.5)@R.T)
Y=T@X
yn=Y[0]*sx; dn=Y[1]*sd
dy=yn-y0
An=A+dy[:,None]; bn=b+dy
Bn=B+np.outer(e,dn-draw)
cn=c-e*dm
Ac=A-A.mean(1,keepdims=True)
P0=np.eye(12)-np.ones((12,12))/12
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("coupled standardized transform\n",T)
print("fc1 edit norm",np.linalg.norm(dy)*np.sqrt(129))
print("fc2 edit norm",np.linalg.norm(np.column_stack([Bn-B,cn-c])))
print("fc1 rowmean before/after std",y.std(),An.mean(1).std())
print("output rowmeans before/after\n",np.column_stack([B.mean(1),Bn.mean(1)]))
print("bias before/after\n",np.column_stack([c,cn]))
print("corrected fc1 singular values",np.linalg.svd(An,compute_uv=False)[:12])
for name,F in [("centered output weights",P0@(Bn-Bn.mean(1,keepdims=True))),("head weight product",P0@(Bn-Bn.mean(1,keepdims=True))@Ac)]:
    K=F@F.T
    print("\n",name)
    print("class norms",np.sqrt(np.diag(K)))
    print("receiver fine Gram\n",Q@K@Q.T)
    print("receiver-to-group Gram\n",Q@K@G.T)
    print("group Gram\n",G@K@G.T)
    for gg,t in zip([[0,3,7,8],[4,6,9,10],[1,2,5,11]],[3,4,5]):
        kk=[i for i in gg if i!=t]; Kd=K[np.ix_(kk,kk)]
        print(gg,"donor diag/off",np.diag(Kd).mean(),(Kd.sum()-np.trace(Kd))/6,
              "target diag/cross",K[t,t],K[t,kk].mean())
np.savez("/work/coupled_geometry.npz",A=An,b=bn,B=Bn,c=cn,dy=dy,e=e,T=T,
         Q=Q,N=N,G=G)
