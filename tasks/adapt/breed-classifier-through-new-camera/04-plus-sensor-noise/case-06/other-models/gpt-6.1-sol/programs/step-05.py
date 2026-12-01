# WHY: Analyze the affine relation between first-layer DC weights and folded biases,
# which may indicate the centering point encoded by batch-normalization folding.
import numpy as np
z=np.load("/work/source_arrays.npz")
D=z["conv1_w"].sum((2,3))
b=z["conv1_b"]
X=np.c_[np.ones(32),D]
coef=np.linalg.lstsq(X,b,rcond=None)[0]
res=b-X@coef
mean_x=-coef[1:]
mean_p=.5+.25*mean_x
print("DC/bias least-squares coefficients:",coef)
print("Implied standardized colour center:",mean_x)
print("Implied photograph colour center:",mean_p)
print("Bias total squared norm (centered):",np.sum((b-b.mean())**2))
print("Bias residual squared norm:",res@res)
print("Tensor regression explained fraction:",
      1-(res@res)/np.sum((b-b.mean())**2))
print("Residual standard deviation:",res.std())
print("Coefficient standard errors:",
      np.sqrt(np.diag(np.linalg.inv(X.T@X))*(res@res)/(32-4)))
np.savez("/work/bias_dc_analysis.npz",coefficient=coef,mean_x=mean_x,
         residual=res,dc=D)
