# WHY: Summarize EXECUTE outputs only, without fitting or evaluating a network in Python.
import numpy as np, hashlib, json
def get(p,key):
    z=np.load(f"/work/pass_{p}.npz")
    if key not in z:
        raise KeyError((p,key,z.files))
    return np.asarray(z[key])
source=np.concatenate([get(p,"source__outputs") for p in range(1,17)]+
                      [get(p,"source__outputs") for p in range(25,34)])
edited=np.concatenate([get(p,"cone_veto__outputs") for p in range(17,25)]+
                      [get(p,"cone_veto__outputs") for p in range(25,34)])
baseline=np.concatenate([get(p,"answer__outputs") for p in range(1,17)])
assert source.shape==edited.shape==(200,2)
ps=source.argmax(axis=1); pe=edited.argmax(axis=1)
changed=np.flatnonzero(ps!=pe)
print("All outputs finite:",bool(np.isfinite(source).all() and np.isfinite(edited).all()))
print("Source prediction counts cat,dog:",np.bincount(ps,minlength=2).tolist())
print("Edited prediction counts cat,dog:",np.bincount(pe,minlength=2).tolist())
print("Agreement:",int((ps==pe).sum()),"/",len(ps))
print("Changed indices:",changed.tolist())
print("Changed directions:",[(int(i),int(ps[i]),int(pe[i])) for i in changed])
for k in [0,1]:
    mask=ps==k
    print("Agreement conditional on SOURCE PREDICTION",k,
          int(np.sum(pe[mask]==ps[mask])),"/",int(mask.sum()))
print("Earlier sign-reversal design agreement on its 128 tested photos:",
      int(np.sum(baseline.argmax(axis=1)==ps[:128])),"/128")
print("Largest absolute edited logit:",float(np.abs(edited).max()))
def sha(p): return hashlib.sha256(open(p,"rb").read()).hexdigest()
print("Answer matches tested cone-veto file:",sha("/work/answer.npz")==sha("/work/cone_veto.npz"))
print("Answer SHA256:",sha("/work/answer.npz"))
summary={"n":200,"agreement":int(np.sum(ps==pe)),"changed_indices":changed.tolist(),
         "source_prediction_counts":np.bincount(ps,minlength=2).tolist(),
         "breed_labels_available":False}
with open("/work/diagnostics.json","w") as f: json.dump(summary,f,indent=2)
