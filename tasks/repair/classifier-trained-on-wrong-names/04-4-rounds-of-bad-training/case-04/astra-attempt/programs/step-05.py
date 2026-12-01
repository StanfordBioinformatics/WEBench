# WHY: Measure label-defined subspaces against unaffected within-group contrasts, using head weights only.
import numpy as np, itertools
w=np.load("/work/supplied.npz"); A=w["fc1_w"]; B=w["fc2_w"]; b=w["fc1_b"]
groups=[[0,3,7,8],[4,6,9,10],[1,2,5,11]]; ts=[3,4,5]; ks=[0,1,2,6,7,8,9,10,11]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Q=[]; N=[]; G=[]
for g,t in zip(groups,ts):
    z=[i for i in g if i!=t]
    q=np.zeros(12); q[t]=np.sqrt(3)/2; q[z]=-1/(2*np.sqrt(3)); Q.append(q)
    n=np.zeros(12); n[z[0]]=1/np.sqrt(2); n[z[1]]=-1/np.sqrt(2); N.append(n)
    n=np.zeros(12); n[z[:2]]=1/np.sqrt(6); n[z[2]]=-2/np.sqrt(6); N.append(n)
    gg=np.zeros(12); gg[g]=.5; G.append(gg)
Q=np.array(Q); N=np.array(N); G=np.array(G)
d=B[ts].mean(0)-B[ks].mean(0); dc=d-d.mean(); y=A.mean(1)
shift=dc*(dc@y/(dc@dc)); Ar=A-shift[:,None]; yr=Ar.mean(1)
Br=B-B.mean(1,keepdims=True)
for name,F in [("fc2 centered",Br),("fc2 times centered fc1",Br@(A-y[:,None])),("fc2 times corrected fc1",Br@Ar)]:
    print("\n",name)
    print("receiver contrasts Gram\n",Q@F@F.T@Q.T)
    print("other contrasts Gram\n",N@F@F.T@N.T)
    print("mean squared magnitude receivers/others",np.linalg.norm(Q@F)**2/3,np.linalg.norm(N@F)**2/6)
    print("global receiver magnitude",np.linalg.norm(Q.sum(0)@F/np.sqrt(3))**2)
    print("coarse-group Gram\n",G@F@F.T@G.T)
    energies=[]
    for triple in itertools.product(*groups):
        q=np.full(12,-1/9); q[list(triple)]=1/3; q/=np.linalg.norm(q)
        energies.append(np.linalg.norm(q@F)**2)
    actual=np.full(12,-1/9); actual[ts]=1/3; actual/=np.linalg.norm(actual)
    print("one-per-group contrast energy quantiles",np.quantile(energies,[0,.1,.25,.5,.75,.9,1]),
          "actual",np.linalg.norm(actual@F)**2)
m=B.mean(1)
mc=m.copy(); mc[ts]-=m[ts].mean(); mc[ks]-=m[ks].mean()
print("\nclass row mean deviations after common shift",mc)
print("row mean vs corrected fc1 direction correlation",np.corrcoef(mc,B@yr)[0,1])
print("class deviations weighted by first-layer row norms")
r=np.linalg.norm(Ar,axis=1); r/=r.mean()
print("norm-weighted means",(B@r)/r.sum())
print("corr row mean/norm-weighted mean",np.corrcoef(m,(B@r)/r.sum())[0,1])
print("fc1 residual rowmean correlations with biases,rownorm,Bmean",
      np.corrcoef(np.vstack([yr,b,np.linalg.norm(Ar,axis=1),B.mean(0)]))[0])
np.savez("/work/subspaces.npz",Q=Q,N=N,G=G,Ar=Ar,shift=shift,Br=Br)
