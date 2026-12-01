# WHY: Summarize the completed EXECUTE measurements and compare predeclared maps;
# verify that the supplied weights remain identical to the initial read-only copy.
import numpy as np
from scipy.special import softmax
orig=[0,1,32,44,2,3,4,5,33,34,6,7,8,9,10,11,24,25,26,27]
manifest=[("original",b) for b in orig]
manifest += [("fur",b) for b in range(8)]
manifest += [("original",b) for b in range(35,44)]
manifest += [("fur",b) for b in range(8,16)]
manifest += [("original",b) for b in range(45,50)]
assert len(manifest)==50
np.save("/work/executed_manifest.npy",np.array(manifest,dtype=object))
Z=[]; types=[]; variants=[]
for p,(family,b) in enumerate(manifest,1):
    z=np.load(f"/work/pass_{p}.npz")["source__outputs"].reshape(2,8,8)
    Z.extend(z); variants.extend([b*2,b*2+1])
    kind=("fur" if family=="fur" else "portrait" if b<24 else
          "desaturated" if b<32 else "body" if b<44 else "texture")
    types.extend([kind]*2)
Z=np.array(Z); types=np.array(types); variants=np.array(variants)
P=softmax(Z,axis=-1)
np.savez("/work/measurement_summary.npz", logits=Z, probabilities=P,
         probe_types=types, variants=variants)
maps=np.load("/work/map_candidates.npz")
for kind in ["portrait","fur","body","desaturated","texture","all"]:
    ix=np.ones(len(Z),bool) if kind=="all" else types==kind
    Q=P[ix].mean(0); L=Z[ix].mean(0)
    print("\nGROUP",kind,"samples per breed",int(ix.sum()))
    print("mean probabilities:\n",np.round(Q,3))
    for ids,ms in [([0,3,4,7],maps["cats"]),([1,2,5,6],maps["dogs"])]:
        ps=np.array([Q[ids,m].sum() for m in ms])
        ls=np.array([L[ids,m].sum() for m in ms])
        print("quad",ids,"candidate probability sums, then logit sums")
        for k in np.argsort(ps)[::-1][:5]:
            print(ms[k].tolist(),round(ps[k],4),round(ls[k],4))
# Compare candidate cat assignments for ordinary colored portraits separately.
ix=np.isin(types,["portrait","fur"])
print("\nColored-portrait mean probabilities\n",np.round(P[ix].mean(0),4))
# Report background-stratified summaries for the second renderer, without fitting.
for bg in range(4):
    ix=(types=="fur")&(((variants//4)%4)==bg)
    print("Fur background",bg,"cat rows, cat columns:\n",
          np.round(P[ix].mean(0)[np.ix_([0,3,4,7],[0,3,4,7])],3))
initial=np.load("/work/weights_copy.npz")
print("Weights unchanged:",all(np.array_equal(np.asarray(W[k]),initial[k]) for k in W))
