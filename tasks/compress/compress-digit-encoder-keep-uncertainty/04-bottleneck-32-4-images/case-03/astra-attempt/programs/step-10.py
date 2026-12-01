# WHY: Summarize recorded EXECUTE results only and verify the frozen submission; no fitting or network evaluation.
import numpy as np, json, hashlib
all_k=[]
for n in [2,3]:
    p=np.load(f"/work/pass_{n}.npz")
    t,s=p["source__outputs"],p["answer__outputs"]
    mt,lt=t[:,:8],t[:,8:]
    ms,ls=s[:,:8],s[:,8:]
    k=np.sum(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+ls-lt,axis=1)/16
    print(f"Pass {n} diagnostic K:",k)
    print(f"Pass {n} mean/max K:",float(k.mean()),float(k.max()))
    all_k.extend(k)
all_k=np.asarray(all_k)
print("All 16 shifted diagnostics, mean/max K:",all_k.mean(),all_k.max())
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==json.load(open("/work/selection_record.json"))["sha256"]
print("Answer unchanged:",digest)
print("Stochastic reconstruction and hidden-test confidence gates were not measured.")
