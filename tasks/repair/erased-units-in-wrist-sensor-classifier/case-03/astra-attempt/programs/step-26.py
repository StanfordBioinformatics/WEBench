# WHY: Analyze initialization-to-trained weight transformations and their symmetry, without evaluating the network.
import numpy as np
z=np.load("/work/weights.npz");ini=np.load("/work/initialization.npz")
B=z["W2"]; B0=ini["W2"]; C=z["W3"]; C0=ini["W3"]; A=z["W1"]; A0=ini["W1"]
lost=z["lost_units"].astype(int); known=np.setdiff1d(np.arange(16),lost)
good=np.flatnonzero(np.linalg.norm(B,axis=1)>1)
TB=B@np.linalg.pinv(B0)
TC=np.linalg.lstsq(C0,C,rcond=None)[0].T
np.set_printoptions(precision=3,suppress=True)
print("B initialization transport rows",TB)
print("C initialization transport",TC)
ij=np.triu_indices(len(good),1)
def co(x,y):return np.corrcoef(np.ravel(x),np.ravel(y))[0,1]
G=TB[np.ix_(good,good)]
print("B transport off-diagonal symmetry",co(G[ij],G.T[ij]))
print("C transport off-diagonal symmetry",co(TC[np.ix_(good,good)][ij],TC.T[np.ix_(good,good)][ij]))
mask=~np.eye(len(good),dtype=bool)
print("B/C transport direct correlation",co(TB[np.ix_(good,good)][mask],TC[np.ix_(good,good)][mask]))
print("B/C transport transpose correlation",co(TB[np.ix_(good,good)][mask],TC.T[np.ix_(good,good)][mask]))
print("projection fraction",np.sum((TB[good]@B0)**2,axis=1)/np.sum(B[good]**2,axis=1))
print("self-only fraction",np.array([(B[j]@B0[j])**2/(B0[j]@B0[j])/(B[j]@B[j]) for j in good]))
print("B transport diagonal",np.diag(TB))
print("C transport diagonal",np.diag(TC))
# Weight-only scalar-feature candidates for initialization amplification.
AA=A-A0
features={"constant":np.ones(320),"A_norm":np.linalg.norm(A,axis=1),
          "A_norm2":np.sum(A*A,axis=1),"A_delta_norm":np.linalg.norm(AA,axis=1),
          "A_delta_norm2":np.sum(AA*AA,axis=1),
          "b1_abs":np.abs(z["b1"]),"b1_delta_abs":np.abs(z["b1"]-ini["b1"])}
for nm,f in features.items():
    U=B0[good]*f[None,:]
    alpha=np.sum(B[good]*U)/np.sum(U*U)
    pred=alpha*U
    err=np.sum((pred-B[good])**2)/np.sum(B[good]**2)
    print("init amplifier",nm,"slope",alpha,"relative error",err)
np.savez("/work/initial_transport.npz",TB=TB,TC=TC,good=good,known=known)
