# WHY: Measure initialization-to-trained correlations in weight-summary directions, including unit-specific initial projections.
import numpy as np
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
mv=np.load("/work/modular_validation.npz");mf=np.load("/work/moment_features.npz")
B=z["W2"];B0=ini["W2"];A=z["W1"];A0=ini["W1"];a=z["b1"];a0=ini["b1"];good=mv["good"]
an=list(mf["anames"]);FA=mf["FA"];Q=mv["QA"]
print("initial/final biases and row means")
print(np.c_[good,ini["b2"][good],z["b2"][good],B0[good].mean(1),B[good].mean(1)])
for k,n in enumerate(an):
    y=B@FA[:,k];f=B0@FA[:,k]
    co=np.corrcoef(f[good],y[good])[0,1]
    slope=(f[good]@y[good])/(f[good]@f[good]+1e-15)
    print(n,"initial projection correlation",round(co,3),"slope",round(slope,2))
print("orthogonal basis initialization correlations")
for k in range(Q.shape[1]):
    y=B@Q[:,k];f=B0@Q[:,k]
    print(k,round(np.corrcoef(f[good],y[good])[0,1],3),
          "slope",round(f[good]@y[good]/(f[good]@f[good]),2))
base=np.c_[np.ones(320),a0,A0[:,:48].sum(1),A0[:,48:].sum(1),np.linalg.norm(A0,axis=1),
           a,A[:,:48].sum(1),A[:,48:].sum(1),np.linalg.norm(A,axis=1)]
initial_features=np.c_[B0@base,ini["b2"],(B0@Q)]
targets=np.c_[B.mean(1),B@Q,z["b2"]]
for k in range(targets.shape[1]):
    cs=np.array([np.corrcoef(initial_features[good,p],targets[good,k])[0,1] for p in range(initial_features.shape[1])])
    order=np.argsort(-np.abs(cs))[:5]
    print("target",k,"strong initial features",[(int(p),round(cs[p],3)) for p in order])
np.savez("/work/initial_projection_features.npz",features=initial_features,base=base,good=good)
