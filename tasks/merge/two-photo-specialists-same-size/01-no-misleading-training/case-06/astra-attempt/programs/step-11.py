# WHY: Analyze EXECUTE's saved diagnostics without fitting, modifying, or selecting candidate weights.
import numpy as np, json, hashlib
r=np.load("/work/pass_1.npz")
with open("/work/packing_map.json") as f:m=json.load(f)
print("Result keys:",r.files)
for n,p in enumerate(("A","B")):
    src=r[p+"__outputs"]
    dst=r["answer__outputs"][:,n*8:(n+1)*8]
    diff=(dst-dst.mean(1,keepdims=True))-(src-src.mean(1,keepdims=True))
    print("\n",p,"specialist logits:\n",src)
    print(p,"candidate logits:\n",dst)
    print("argmax agreement",np.argmax(src,1)==np.argmax(dst,1))
    print("centered max-absolute differences per image",np.max(np.abs(diff),axis=1))
    print("centered relative L2 per image",np.linalg.norm(diff,axis=1)/(np.linalg.norm(src-src.mean(1,keepdims=True),axis=1)+1e-12))
    for act,key in (("pooled","conv6"),("fc1","fc1")):
        full=r[p+"__"+act]
        keep=np.array(m[p][key])
        omitted=np.setdiff1d(np.arange(128),keep)
        print(act,"nonzero source units per image",(full>0).sum(1))
        print(act,"omitted L1 fraction",full[:,omitted].sum(1)/(full.sum(1)+1e-12),
              "omitted maximum",full[:,omitted].max(1))
        saved=r["answer__"+act][:,n*64:(n+1)*64]
        print(act,"retained max absolute difference",np.abs(saved-full[:,keep]).max(1))
actual=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
expected=open("/work/frozen_answer.sha256").read().strip()
print("\nFrozen answer unchanged:",actual==expected)
