# WHY: Write the final first layer using only weight-derived spectral metrics,
# DC constraints, and a regularized kernel-norm preservation objective.
import numpy as np
from scipy.optimize import brentq

D=np.load("/work/source_weights.npz")
M=np.load("/work/inferred_metrics.npz")
G=np.load("/work/padding_geometry.npz")
P=np.load("/work/path_geometry.npz")
w=D["conv1_w"].reshape(32,45)
bias=D["conv1_b"].copy()
pos=G["pos"]
keep=np.flatnonzero(np.abs(pos[:,1])<=1)
J=np.concatenate([15*c+keep for c in range(3)])

# Average three nearly equally supported spectral metrics to reduce
# dependence on the uncertain low-frequency cutoff.
C0=sum(np.kron(M["K_"+key],M["C_"+key])
       for key in ["0.025","0.04","0.06545"])/3

A=np.zeros((27,3))
for c in range(3):
    A[c*9:(c+1)*9,c]=1
dc=D["conv1_w"].sum(axis=(2,3))
answer=np.empty((32,27))
projected=np.empty_like(answer)
gains=[]; cosines=[]; ratios=[]; errors=[]
tau=9.0

for o in range(32):
    C=C0*np.tile(P["masks"][o],(3,3))
    Ct=C[np.ix_(J,J)]
    r=C[J,:]@w[o]
    v=np.linalg.solve(Ct,r)
    H=np.linalg.solve(Ct,A)
    F=A.T@H
    baseline=H@np.linalg.solve(F,dc[o])
    v+=H@np.linalg.solve(F,dc[o]-A.T@v)
    contrast=v-baseline
    source_norm2=w[o]@C@w[o]
    baseline_norm2=baseline@Ct@baseline
    contrast_norm2=contrast@Ct@contrast

    # Minimize, subject to exact RGB DC preservation:
    # ||embedded(v_new)-w||_C^2
    #   + tau * (||v_new||_Ct - ||w||_C)^2.
    # Orthogonality reduces this weight-only problem to one scalar.
    def derivative(t):
        target_norm2=baseline_norm2+t*t*contrast_norm2
        return (t-1)+tau*t*(1-np.sqrt(source_norm2/target_norm2))
    gain=brentq(derivative,0.,10.,xtol=1e-13)
    new=baseline+gain*contrast
    answer[o]=new
    projected[o]=v
    gains.append(gain)

    embedded=np.zeros(45); embedded[J]=new
    target_norm2=new@Ct@new
    cross=embedded@C@w[o]
    cosines.append(cross/np.sqrt(source_norm2*target_norm2))
    ratios.append(np.sqrt(target_norm2/source_norm2))
    diff=embedded-w[o]
    errors.append(diff@C@diff/source_norm2)

outw=answer.reshape(32,3,3,3).astype(np.float64)
outb=bias.astype(np.float64)
assert outw.shape==(32,3,3,3) and outb.shape==(32,)
assert np.isfinite(outw).all() and np.isfinite(outb).all()
assert max(np.abs(outw).max(),np.abs(outb).max())<1e6
assert np.array_equal(outb,D["conv1_b"])
np.savez("/work/answer.npz",conv1_w=outw,conv1_b=outb)
np.savez("/work/final_design_diagnostics.npz",
         spectral_metric=C0, gains=np.array(gains),
         cosines=np.array(cosines), norm_ratios=np.array(ratios),
         relative_errors=np.array(errors), projection=projected)

print("FINAL WEIGHT-ONLY PROJECTION DIAGNOSTICS")
print("Mean metric cosine:",np.mean(cosines))
print("Mean relative squared kernel error:",np.mean(errors))
print("Metric norm-ratio range:",min(ratios),max(ratios))
print("Contrast gains:",np.round(gains,4))
print("Per-filter metric cosines:",np.round(cosines,4))
print("Maximum DC-sum error:",np.max(np.abs(outw.sum(axis=(2,3))-dc)))
print("Maximum DC-sum error after float32 rounding:",
      np.max(np.abs(outw.astype(np.float32).astype(np.float64).sum(axis=(2,3))-dc)))
print("Maximum absolute submitted weight:",np.max(np.abs(outw)))
print("Biases unchanged:",np.array_equal(outb,D["conv1_b"]))
print("Saved /work/answer.npz")
