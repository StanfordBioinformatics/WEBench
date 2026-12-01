# WHY: Derive an affine sensor correction from posterior moments and source
# covariance. All network-related calculations are weight products only.
import numpy as np
import sys
sys.path.insert(0,"/work")
import sensor_model as sm

draws = np.load("/work/sensor_posterior.npy")
q = draws.reshape(-1,24)
A = sm.forward(q)
means = np.einsum("bij,j->bi",A,sm.mu)+q[:,12:]
EA = A.mean(axis=0)
mean_new = means.mean(axis=0)
centered_means = means-mean_new
mean_variance = centered_means.T@centered_means/len(q)
sensor_covariance = (A@sm.C@A.transpose(0,2,1)).mean(axis=0)
predictive_covariance = sensor_covariance+mean_variance
# Source-coordinate conditional-mean linear predictor:
# x_hat = source_mu + B (x_new - mean_new).
B = np.linalg.solve(predictive_covariance,EA@sm.C).T

B_original = np.zeros((12,12))
B_original[np.ix_(sm.order,sm.order)] = B
mean_original = np.empty(12)
mean_original[sm.order] = mean_new
net = dict(np.load("/work/source.npz"))
P_original = net["P"].copy()
net["mu"] = mean_original
net["P"] = P_original@B_original
np.savez("/work/bayes_linear.npz",**net)

# Analytic residual covariance for affine reconstruction, averaged over the
# sensor posterior and the source's given first two moments.
C = np.load("/work/statistics.npz")["C"]
residual = sm.C-B@EA@sm.C
residual = (residual+residual.T)/2
residual_original = np.zeros((12,12))
residual_original[np.ix_(sm.order,sm.order)] = residual
V_z = P_original@residual_original@P_original.T
first_layer_variance = np.einsum("ij,jk,ik->i",net["W1"],V_z,net["W1"])
print("estimated new-sensor population mean:",mean_original)
print("reconstruction residual eigenvalues in source-normalized units:",
      np.linalg.eigvalsh(V_z))
print("total expected normalized squared reconstruction error:",np.trace(V_z))
print("first-layer linear-form uncertainty variance, min/median/max:",
      first_layer_variance.min(),np.median(first_layer_variance),
      first_layer_variance.max())
print("first-layer weight norms, min/median/max:",
      np.linalg.norm(net["W1"],axis=1).min(),
      np.median(np.linalg.norm(net["W1"],axis=1)),
      np.linalg.norm(net["W1"],axis=1).max())
print("all correction entries finite:",all(np.isfinite(a).all() for a in net.values()))
np.savez("/work/bayes_correction.npz",EA=EA,mean_new=mean_new,B=B,
         mean_variance=mean_variance,sensor_covariance=sensor_covariance,
         predictive_covariance=predictive_covariance,V_z=V_z,
         first_layer_variance=first_layer_variance)
