# WHY: Descriptive summary of the prebuilt morphology diagnostics from saved EXECUTE results.
import numpy as np
from scipy.special import softmax, expit
np.set_printoptions(precision=4,suppress=True,linewidth=150)
z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(41,51)])
meta=np.load("/work/morphology_meta.npy")
np.save("/work/morphology_all_logits.npy",z)
means=[]; probs=[]
for j in range(8):
    a=z[meta[:,0]==j]
    means.append(a.mean(axis=0))
    probs.append(softmax(a,axis=-1).mean(axis=0))
print("Mean logits by drawn breed:\n",np.array(means))
print("Mean softmax probabilities by drawn breed:\n",np.array(probs))
for a,b in [(0,3),(1,7),(2,5),(4,6)]:
    vals=[]
    for j in [a,b]:
        q=z[meta[:,0]==j]
        vals.append(float(expit(q[:,a]-q[:,b]).mean()))
    print("P(unit",a,"| pair",a,b,") on drawn breeds",a,b,":",vals)
# Audit-friendly record of measurements, separate from the submitted score matrix.
np.savez("/work/measurement_summary.npz",
         original_mean_prob=softmax(np.load("/work/original_all_logits.npy"),axis=-1).mean(axis=0),
         morphology_mean_prob=np.array(probs),
         morphology_mean_logits=np.array(means))
