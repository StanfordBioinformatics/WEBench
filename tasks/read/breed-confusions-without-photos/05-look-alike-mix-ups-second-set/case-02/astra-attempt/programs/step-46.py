# WHY: Summarize saved logits and decompose weight-head geometry without fitting.
import numpy as np
from scipy.special import softmax, expit
np.set_printoptions(precision=4,suppress=True,linewidth=150)
z=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(1,41)]).reshape(80,8,8)
np.save("/work/original_all_logits.npy",z)
print("Mean softmax probabilities, 80 drawings per breed:\n",softmax(z,axis=-1).mean(axis=0))
print("Mean logits:\n",z.mean(axis=0))
for a,b in [(0,3),(1,7),(2,5),(4,6)]:
    d=z[:,:,a]-z[:,:,b]
    print("Pair",a,b,"P(a | a,b), rows a,b:",
          expit(d[:,[a,b]]).mean(axis=0),
          "mean logit differences:",d[:,[a,b]].mean(axis=0))
print("Descriptive results by pre-existing framing mode (no sample selection):")
for mode in range(4):
    sel=(np.arange(80)//4)%4==mode
    print("mode",mode)
    for a,b in [(0,3),(1,7),(2,5),(4,6)]:
        d=z[sel,:,a]-z[sel,:,b]
        print((a,b),np.round(expit(d[:,[a,b]]).mean(axis=0),3))
for inds in [[0,1,3,7],[2,4,5,6]]:
    for name,F in [("fc2",W["fc2_w"]),
                   ("head product",W["fc2_w"]@W["fc1_w"])]:
        A=F[inds]-F[inds].mean(axis=0)
        ev,V=np.linalg.eigh(A@A.T)
        order=np.argsort(ev)[::-1]
        print(inds,name,"eigenvalues",ev[order],
              "leading label direction",V[:,order[0]])
