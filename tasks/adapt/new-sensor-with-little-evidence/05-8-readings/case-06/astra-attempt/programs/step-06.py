# WHY: Verify the moment-derived affine correction algebraically and write the final network without evaluating it.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/posterior_moments.npz")
C=np.load("/work/summaries.npz")["C"]
P=D["P"]
EA,meanx,covx,L=M["EA"],M["meanx"],M["covx"],M["L"]
cross=C@EA.T
print("linear conditional-mean normal-equation residual",
      np.linalg.norm(L@covx-cross))
print("residual covariance symmetry error",np.linalg.norm(M["resid"]-M["resid"].T))

def reconstruction_error(F,center):
    bias=F@(meanx-center)
    return C+F@covx@F.T-F@cross.T-cross@F.T+np.outer(bias,bias)

for name in ["mle_candidate","mean_inverse_candidate","bayes_linear_candidate"]:
    N=np.load("/work/"+name+".npz")
    F=np.linalg.solve(P,N["P"])
    E=reconstruction_error(F,N["mu"])
    Ez=P@E@P.T
    print(name,
          "posterior standardized reconstruction MSE",np.trace(Ez),
          "W1-weighted quadratic reconstruction error",
          np.trace(D["W1"]@Ez@D["W1"].T))
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}
answer["mu"]=np.array(meanx,dtype=np.float64)
answer["P"]=np.array(P@L,dtype=np.float64)
for k,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    print(k,a.shape,a.dtype,"max absolute",np.max(np.abs(a)))
np.savez("/work/answer.npz",**answer)
print("Saved /work/answer.npz; no classifier executions or accuracy tests were performed.")
