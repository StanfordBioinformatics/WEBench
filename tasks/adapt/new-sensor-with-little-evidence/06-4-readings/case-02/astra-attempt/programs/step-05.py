# WHY: Write an analytic affine calibration from sensor posterior moments.
# Compare only algebraic input/preactivation error, never network outputs.
import numpy as np
D=np.load("/work/source_arrays.npz")
M=np.load("/work/calibration_posterior.npz")
names=["mu","P","W1","b1","W2","b2","W3","b3"]
answer={name:np.array(D[name],dtype=np.float64,copy=True) for name in names}
K=M["K"]
answer["mu"]=np.array(M["newmean"],dtype=np.float64)
answer["P"]=np.array(D["P"]@K,dtype=np.float64)
np.savez("/work/answer.npz",**answer)

C=M["source_C"]; V=M["newcov"]; Amean=M["Amean"]
mu=D["mu"]; newmean=M["newmean"]
F=D["W1"]@D["P"]
def algebraic_risk(B,c):
    # Original estimate is B*x' + c; moments are posterior predictive moments.
    error_mean=mu-B@newmean-c
    cov=C-C@Amean.T@B.T-B@Amean@C+B@V@B.T
    err=cov+np.outer(error_mean,error_mean)
    return np.trace(D["P"]@err@D["P"].T),np.trace(F@err@F.T)
print("Moment-model risks: whitened input, first-layer preactivation")
print("Unchanged preprocessing:",algebraic_risk(np.eye(12),np.zeros(12)))
print("Submitted preprocessing:",algebraic_risk(K,mu-K@newmean))
print("Classifier layers unchanged:",
      all(np.array_equal(answer[k],D[k]) for k in names[2:]))
for name in names:
    a=answer[name]
    assert a.dtype==np.float64 and np.isfinite(a).all() and np.abs(a).max()<=1e6
    print(name,a.shape,"maximum magnitude",np.abs(a).max())
print("Saved /work/answer.npz. No network execution or accuracy test was performed.")
