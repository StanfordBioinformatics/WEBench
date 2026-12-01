# WHY: Analyze only cached EXECUTE results for the already-fixed candidate; do not run a network or change weights.
import numpy as np, json, hashlib
idx=json.load(open("/work/packing_indices.json"))
runs=[np.load(f"/work/pass_{k}.npz") for k in range(1,9)]
print("Result keys",runs[0].files)
for i,p in enumerate(("A","B")):
    src=np.concatenate([z[p+"__outputs"] for z in runs])
    dst=np.concatenate([z["answer__outputs"][:,8*i:8*(i+1)] for z in runs])
    centered=(dst-dst.mean(1,keepdims=True))-(src-src.mean(1,keepdims=True))
    eq=(src.argmax(1)==dst.argmax(1))
    print("\nGroup",p,"argmax agreement",int(eq.sum()),"/",len(eq))
    print("centered logit error max",np.max(np.abs(centered)),
          "RMS",np.sqrt(np.mean(centered**2)),
          "per-image max quantiles",np.quantile(np.max(np.abs(centered),axis=1),[0,.25,.5,.9,1]))
    print("disagreement image indices",np.flatnonzero(~eq).tolist())
    for act,ikey in (("pooled","conv6"),("fc1","fc1")):
        a=np.concatenate([z[p+"__"+act] for z in runs])
        d=np.concatenate([z["answer__"+act][:,64*i:64*(i+1)] for z in runs])
        keep=np.array(idx[p+"_"+ikey]); drop=np.setdiff1d(np.arange(128),keep)
        print(act,"retained error max",np.max(np.abs(a[:,keep]-d)),
              "discarded max",np.max(a[:,drop]),
              "discarded mean",a[:,drop].mean(),
              "discarded fraction nonzero",np.mean(a[:,drop]>0),
              "discarded squared-norm fraction",np.sum(a[:,drop]**2)/max(np.sum(a**2),1e-30))
        print(act,"active channel count per image quantiles",
              np.quantile(np.sum(a>0,axis=1),[0,.25,.5,.9,1]))
print("\nUnchanged answer SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
