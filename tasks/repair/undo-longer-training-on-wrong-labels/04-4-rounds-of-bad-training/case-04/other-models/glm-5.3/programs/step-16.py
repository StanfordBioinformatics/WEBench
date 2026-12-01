# WHY: Diagnostics for the fc1 damage. Theory: during the fine-tune, for a group-A
# photo (label 3), the error signal into fc1 is delta_j = (sum_c p_c r_c[j] - r_3[j])*1[z_j>0]
# ~= q_A[j] early on (q_A = mean of the four group-A healthy rows minus the impostor row).
# Adam then moves b1_j by ~ -c_A*q_A[j] and fc1[j,:] by ~ -c_A*q_A[j]*x_A (x_A = g-space
# profile of group-A photos, x_A >= 0 since g >= 0). Tests: (1) regress fc1_b on q_A,q_B
# (should give NEGATIVE coefficients, significant vs random-direction null);
# (2) per-column regression of fc1 on -q_A: coefficients should be mostly >= 0 and
# proportional to x_A >= 0. All computed from the given weights only.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].astype(float); b2 = W["fc2_b"].astype(float)
F1 = W["fc1_w"].astype(float); b1 = W["fc1_b"].astype(float)
VA=[2,8,10]; VB=[5,9,11]; U=[0,1,4,7]; GA=VA+[3]; GB=VB+[6]
def nz(v): return v/np.linalg.norm(v)
rng = np.random.default_rng(0)

# mu-ish direction: -(sum of rows) ~ (scaled) sum of the drift directions of all damaged rows
S = R1.sum(0); uhat = nz(-S)
print("uhat(= -sum rows): posfrac %.3f mean-coord %.4f" % (np.mean(uhat>0), uhat.mean()))

qA_raw = R1[GA].mean(0) - R1[3]
qB_raw = R1[GB].mean(0) - R1[6]
qA = nz(qA_raw - (qA_raw@uhat)*uhat)
qB = nz(qB_raw - (qB_raw@uhat)*uhat)
print("qA_raw: norm %.3f cos-uhat %+.3f | qB_raw: norm %.3f cos-uhat %+.3f" %
      (np.linalg.norm(qA_raw), qA_raw@uhat, np.linalg.norm(qB_raw), qB_raw@uhat))
print("cleaned cos(qA,qB) = %+.3f" % (qA@qB))

def regress(y, X):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta
X = np.column_stack([qA, qB, np.ones(128)])
beta = regress(b1, X)
print("\n=== fc1_b ~ a*qA + b*qB + 1 ===")
print("coefs: qA %+.4f  qB %+.4f" % (beta[0], beta[1]))
print("drift magnitude along qA: %.4f (||b1||=%.3f, typical |qA|=%.3f)"
      % (abs(beta[0]), np.linalg.norm(b1), np.mean(np.abs(qA))))
# null: random directions orthogonal to uhat
nullA=[]; nullB=[]
for _ in range(4000):
    d1 = rng.standard_normal(128); d2 = rng.standard_normal(128)
    d1 = nz(d1-(d1@uhat)*uhat); d2 = nz(d2-(d2@uhat)*uhat)
    Xr = np.column_stack([d1,d2,np.ones(128)])
    br = regress(b1, Xr); nullA.append(br[0]); nullB.append(br[1])
nullA=np.array(nullA); nullB=np.array(nullB)
print("null qA-coef: mean %+.4f std %.4f -> observed %+.4f = %.1f sigma (negative side)"
      % (nullA.mean(), nullA.std(), beta[0], (beta[0]-nullA.mean())/nullA.std()))
print("null qB-coef: mean %+.4f std %.4f -> observed %+.4f = %.1f sigma"
      % (nullB.mean(), nullB.std(), beta[1], (beta[1]-nullB.mean())/nullB.std()))
print("frac of null < observed qA coef: %.4f" % np.mean(nullA < beta[0]))
print("frac of null < observed qB coef: %.4f" % np.mean(nullB < beta[1]))

# per-column regression: fc1[:,k] ~ -qA -> coefficient ~ c*x_A[k] >= 0
Z = np.column_stack([-qA, -qB, np.ones(128)])
coefs = np.array([regress(F1[:,k], Z) for k in range(128)])
xa, xb = coefs[:,0], coefs[:,1]
print("\n=== per-column fc1 regressions (estimates of c*x_A[k], c*x_B[k]) ===")
print("x_A est: posfrac %.3f mean %+.4f std %.4f ; x_B est: posfrac %.3f mean %+.4f std %.4f"
      % (np.mean(xa>0), xa.mean(), xa.std(), np.mean(xb>0), xb.mean(), xb.std()))
# null for posfrac/mean
nullpos=[]; nullmean=[]
for _ in range(500):
    d = nz(rng.standard_normal(128)); d = nz(d-(d@uhat)*uhat)
    Zr = np.column_stack([-d, np.ones(128)])
    c2 = np.array([regress(F1[:,k], Zr)[0] for k in range(128)])
    nullpos.append(np.mean(c2>0)); nullmean.append(c2.mean())
print("null (random dir): posfrac mean %.3f std %.3f ; coef-mean mean %+.4f std %.4f"
      % (np.mean(nullpos), np.std(nullpos), np.mean(nullmean), np.std(nullmean)))
print("=> x_A posfrac z = %.1f, x_B posfrac z = %.1f" %
      ((np.mean(xa>0)-np.mean(nullpos))/np.std(nullpos), (np.mean(xb>0)-np.mean(nullpos))/np.std(nullpos)))
print("cos(x_A_est, x_B_est) = %+.3f" % ((xa@xb)/np.linalg.norm(xa)/np.linalg.norm(xb)))
print("x_A est: top-10 coords", np.argsort(-xa)[:10], " bottom-10", np.argsort(xa)[:10])
np.savez("/work/diag1.npz", uhat=uhat, qA=qA, qB=qB, xa=xa, xb=xb, beta=beta)
