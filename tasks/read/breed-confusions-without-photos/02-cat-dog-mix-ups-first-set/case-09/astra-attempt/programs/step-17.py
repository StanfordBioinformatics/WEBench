# WHY: Descriptively summarize EXECUTE outputs and compute weight-only contrasts, without fitting or running a network.
import numpy as np, json
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
meta=json.load(open("/work/probes/meta.json"))
outs=[]
for p in range(1,13):
    d=np.load(f"/work/pass_{p}.npz")
    if p==1: print("saved output keys",d.files)
    k=next(k for k in d.files if "outputs" in k)
    outs.append(d[k])
L=np.concatenate(outs).reshape(3,8,8,8)
P=softmax(L,axis=-1)
print("Mean probabilities, rows = listed breeds:\n",P.mean(axis=(0,1)))
print("Mean logits:\n",L.mean(axis=(0,1)))
for s in range(3):
    print("setting",s,"mean probabilities\n",P[s].mean(axis=0))
print("Birman minus Siamese, per paired rendering, in logit contrast (unit 0 - unit 1):")
D=L[:,:,2,0]-L[:,:,2,1]-L[:,:,7,0]+L[:,:,7,1]
print(D, "mean",D.mean())
F=np.array(W["fc2_w"])
for name,M in [("fc2",F),("head_product",F@W["fc1_w"])]:
    print(name)
    for a,b in [(0,1),(2,7),(3,5),(4,6)]:
        d=M[a]-M[b]
        print("direction",a,b,"norm",np.linalg.norm(d),
              "dot with units centered",np.round((M-M.mean(axis=0))@d,4))
    print("normalized contrast alignment (0-1 versus 2-7)",
          np.dot(M[0]-M[1],M[2]-M[7])/
          (np.linalg.norm(M[0]-M[1])*np.linalg.norm(M[2]-M[7])))
np.savez("/work/probes/summary12.npz",logits=L,probabilities=P)
