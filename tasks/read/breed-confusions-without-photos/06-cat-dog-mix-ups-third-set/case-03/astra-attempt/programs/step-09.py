# WHY: Summarize saved EXECUTE outputs without fitting a model or changing probes.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
outs=[]
for p in range(1,5):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    outs.append(z["source__outputs"])
Z=np.concatenate(outs).reshape(8,8,8)
P=softmax(Z,axis=-1)
names=["Abyssinian","Bengal","Chihuahua","Egyptian Mau","Japanese Chin","Maine Coon","Pomeranian","Yorkshire Terrier"]
pairs=np.array([2,7,0,6,5,4,3,1])
print("Mean probabilities, drawings only:\n",P.mean(0))
for j,n in enumerate(names):
    delta=Z[:,j,pairs[j]]-Z[:,j,j]
    print(n,"other-own mean",delta.mean().round(3),"by framing",
          [round(float(delta[t::4].mean()),3) for t in range(4)],
          "mean probability argmax",P[:,j].mean(0).argmax())
np.save("/work/observed_portraits_first64.npy",Z)
