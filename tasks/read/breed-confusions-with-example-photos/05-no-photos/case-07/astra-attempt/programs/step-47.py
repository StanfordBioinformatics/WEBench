# WHY: Descriptive summaries of saved EXECUTE outputs, separated by fixed probe family.
import numpy as np, json
from scipy.special import softmax
L=np.concatenate([np.load(f"/work/pass_{p}.npz")["source__outputs"]
                  for p in range(1,41)])
P=softmax(L,axis=1)
meta=json.load(open("/work/probes_meta.json"))
J=np.array([x["breed"] for x in meta])
K=np.array([x["kind"] for x in meta])
V=np.array([x["variant"] for x in meta])
for kind,name in enumerate(["portraits","whole animals","coat fields"]):
    print("\n",name)
    for j in range(8):
        z=(J==j)&(K==kind)
        print(j,"mean P",np.round(P[z].mean(0),3),
              "mean margins [0-3,1-4,2-7,5-6]",
              np.round((L[z][:,[0,1,2,5]]-L[z][:,[3,4,7,6]]).mean(0),2))
print("\nCocker dog-unit probabilities by fixed coat palette (not renormalized):")
for kind in [0,1]:
    for c in range(6):
        z=(J==3)&(K==kind)&(V%6==c)
        print("kind/coat",kind,c,"n",z.sum(),
              np.round(P[z].mean(0)[[0,1,3,4]],3))
np.savez("/work/probe_summary.npz",logits=L,probabilities=P,breed=J,kind=K,variant=V)
