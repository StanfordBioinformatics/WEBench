# WHY: Compare several weight-only compositions; none computes activations for an input.
import numpy as np
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=w["fc2_w"]; H=w["fc1_w"]
for k in range(1,7):
    A=w[f"conv{k}_w"]; b=w[f"conv{k}_b"]
    print(k,"w mean/std",round(A.mean(),4),round(A.std(),4),
          "b quantiles",np.round(np.quantile(b,[0,.1,.5,.9,1]),3))
for tag,P in [("signed head",F@H),("positive fc1",F@np.maximum(H,0)),
              ("squared fc1",F@(H**2))]:
    print(tag, "correlations\n",np.corrcoef(P))
    np.save("/work/head_"+tag.replace(" ","_")+".npy",P)
C1=w["conv1_w"]
print("conv1 bias",np.round(w["conv1_b"],3))
print("conv1 RGB sums\n",C1.sum((2,3)))
print("conv1 RGB norms\n",np.sqrt((C1*C1).sum((2,3))))
