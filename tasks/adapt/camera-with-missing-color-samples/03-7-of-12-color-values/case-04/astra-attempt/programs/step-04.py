# WHY: Construct the analytic covariance-based camera inverse and fold it into conv1.
# All calculations use supplied weights and moments recovered from those weights.
import numpy as np
S = np.load("/work/source_arrays.npz")
M = np.load("/work/moment_analysis.npz")
A = S["conv1_w"].reshape(96,12)
Sigma, mu = M["Sigma_full"], M["mu"]
T = np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s = 2*a+b
        for k in range(3):
            for c in range(3):
                T[4*k+s,4*c+s] = S["cam_resp"][a,b,k,c]
active = np.flatnonzero(np.linalg.norm(T,axis=1)>0)
Ta = T[active]
K = Ta@Sigma@Ta.T
Ra = np.linalg.solve(K, Ta@Sigma).T
R = np.zeros((12,12))
R[:,active] = Ra
P = R@T
offset = 2*(T@np.ones(12)-np.ones(12))
intercept = mu-R@(T@mu+offset)
Anew = A@R

answer = {k:S[k].copy().astype(np.float64) for k in S.files if k!="cam_resp"}
answer["conv1_w"] = Anew.reshape(96,3,2,2)
answer["bn1_mean"] = S["bn1_mean"]-A@intercept
np.savez("/work/answer.npz",**answer)
np.savez("/work/camera_inverse.npz",T=T,R=R,offset=offset,
         intercept=intercept,Sigma=Sigma,mu=mu,active=active)

E = Sigma - Ra@Ta@Sigma
E = (E+E.T)/2
source_var = np.einsum("oi,ij,oj->o",A,Sigma,A)
lost_var = np.einsum("oi,ij,oj->o",A,E,A)
fractions = lost_var/source_var
print("Camera observable covariance condition:",np.linalg.cond(K))
print("Camera reconstruction identity error:",np.max(np.abs(Ta@Ra-np.eye(7))))
print("RGB pixel RMSE in [0,1] units:",np.sqrt(np.diag(E)).reshape(3,4)/4)
print("Lost conv1 variance fraction quantiles:",
      np.quantile(fractions,[0,.25,.5,.75,.9,.95,1]))
print("Mean lost BN-normalized variance:",np.mean(fractions))
print("Largest loss channels (channel, loss fraction, source variance):")
for j in np.argsort(fractions)[-12:][::-1]:
    print(j, fractions[j], source_var[j])
print("Changed conv1 max magnitude:",np.max(np.abs(Anew)))
print("Changed BN1 mean range:",answer["bn1_mean"].min(),answer["bn1_mean"].max())
print("Saved",len(answer),"arrays to /work/answer.npz")
