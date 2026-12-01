# WHY: Identify candidate fault subspaces from head weight correlations and
# class-group moment structure, without evaluating network behavior.
import numpy as np
D=np.load("/work/weights.npz"); A=D["fc1_w"]; a=D["fc1_b"]; B=D["fc2_w"]; b=D["fc2_b"]
neg=[[0,4,5],[2,9,11],[3,8,10]]; dead=np.array(sum(neg,[])); live=np.array([1,7,6])
m=B[dead].mean(0); q=B[live].mean(0); d=q-m
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("m q d norms",np.linalg.norm(m),np.linalg.norm(q),np.linalg.norm(d))
print("m q cosine",m@q/(np.linalg.norm(m)*np.linalg.norm(q)))
for name,x in [("m",m),("q",q),("d",d),("Arowmean",A.mean(1))]:
    print(name,"mean/std",x.mean(),x.std(),"Arowmean corr",np.corrcoef(x,A.mean(1))[0,1])
    print("A projection norm",np.linalg.norm(x@A)/np.linalg.norm(x))
print("q vector",q)
u,s,v=np.linalg.svd(A,full_matrices=False)
print("A SVD projections (mode, sval, m, q, d, ones):")
for i in range(16):
    print(i,round(s[i],4),round(u[:,i]@m/np.linalg.norm(m),4),
          round(u[:,i]@q/np.linalg.norm(q),4),
          round(u[:,i]@d/np.linalg.norm(d),4),
          round(v[i]@np.ones(128)/np.sqrt(128),4))
# Determine common fc1 direction from its positive-mean rows.
pos=np.maximum(A.mean(1),0)
vpos=pos@A/(pos@pos)
print("positive-row regression direction: norm mean std",
      np.linalg.norm(vpos),vpos.mean(),vpos.std())
print("posvector cosine with q/m/d",
      [pos@x/(np.linalg.norm(pos)*np.linalg.norm(x)) for x in [q,m,d]])
print("fc2 coefficients on positive-row direction", B@pos/(pos@pos))
# Compare class-row Gram geometry for two algebraic ways of cancelling status offsets.
Q=np.linalg.qr(np.stack([m,q],axis=1))[0]
models={}
models["status-centering"]=B.copy()
models["status-centering"][dead]-=m
models["status-centering"][live]-=q
models["status-projection"]=B-B@Q@Q.T
for name,C in models.items():
    print("\nMODEL",name)
    print("norms",np.linalg.norm(C,axis=1))
    for k,g in enumerate(neg):
        V=C[g]; t=C[live[k]]; c=V.mean(0)
        off=(np.sum(V@V.T)-np.sum(V*V))/6
        print("group",k,"donor mean norm",np.linalg.norm(c),
              "donor pair dot",off,"target-to-donor mean dot",t@c,
              "donor residual norms",np.linalg.norm(V-c,axis=1),
              "target residual norm",np.linalg.norm(t-c))
    print("row-mean projections",C@A.mean(1))
    print("positive-row projections",C@pos)
