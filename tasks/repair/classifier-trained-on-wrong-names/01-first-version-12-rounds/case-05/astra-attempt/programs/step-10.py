# WHY: Identify low-signal head units from weight energy and initialization-scale bounds, without evaluating activations.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"].copy(); B=W["fc2_w"].copy()
p=np.load("/work/conditional_prior.npz")
shift=p["shift_4"]; shrink=float(p["shrink_4"])
r=A.mean(1)
Ac=A-r[:,None]
energy=np.sum(Ac*Ac,axis=1)
print("Centered incoming energy quantiles",np.quantile(energy,[0,.05,.1,.25,.5,.75,.95,1]))
print("unit, centered incoming energy, row mean, output norm/max, proposed mean correction, centered range")
for j in np.argsort(energy)[:35]:
    print(j,energy[j],r[j],np.linalg.norm(B[:,j]),np.max(np.abs(B[:,j])),
          shrink*shift[j]/np.sqrt(128),np.min(Ac[j]),np.max(Ac[j]))
# A confidence mask protects weakly trained, negatively gated units.
initial_energy=127/(3*128)
confidence=np.clip((energy-initial_energy)/0.20,0,1)
confidence[r>=0.0]=1.0
print("protected or partially protected units")
for j in np.flatnonzero(confidence<1):
    print(j,"confidence",confidence[j],"mean change",shrink*shift[j]/np.sqrt(128),
          "masked",confidence[j]*shrink*shift[j]/np.sqrt(128))
np.save("/work/incoming_confidence.npy",confidence)
