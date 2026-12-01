# WHY: Summarize returned EXECUTE values and audit the saved construction without fitting or changing any weights.
import numpy as np, hashlib
np.set_printoptions(precision=6,linewidth=160,suppress=True)
p1=np.load("/work/pass_1.npz"); p2=np.load("/work/pass_2.npz")
p3=np.load("/work/pass_3.npz"); p4=np.load("/work/pass_4.npz")
maps=np.load("/work/final_maps.npz")
for j,tag in enumerate(["A","B"]):
    source=np.concatenate([p1[tag+"__outputs"],p2[tag+"__outputs"],p4[tag+"__outputs"]])
    candidate=np.concatenate([p3["answer__outputs"],p2["answer__outputs"],p4["answer__outputs"]])[:,j*8:(j+1)*8]
    diff=candidate-source
    centered=diff-diff.mean(1,keepdims=True)
    print(tag,"11-probe argmax agreement",np.sum(source.argmax(1)==candidate.argmax(1)),"/ 11")
    print("per-probe max centered logit difference",np.max(np.abs(centered),axis=1))
    print("per-probe source top-two margin",np.sort(source,axis=1)[:,-1]-np.sort(source,axis=1)[:,-2])
    for act in ["conv6","fc1"]:
        s=np.concatenate([p1[tag+"__"+act],p2[tag+"__"+act],p4[tag+"__"+act]])
        c=np.concatenate([p3["answer__"+act],p2["answer__"+act],p4["answer__"+act]])[:,j*64:(j+1)*64]
        ids=maps[tag+"_"+act]; drop=np.setdiff1d(np.arange(128),ids)
        axes=(1,2,3) if act=="conv6" else (1,)
        print(act,"per-probe omitted activation sum",s[:,drop].sum(axis=axes))
        print(act,"retained maximum activation difference",np.max(np.abs(c-s[:,ids])))
a=np.load("/work/answer.npz")
for k in a.files:
    if k.startswith(("conv1_","conv2_","conv3_","conv4_","conv5_")) or k=="attn_q":
        assert np.array_equal(a[k],W["base_"+k])
assert not a["fc1_w"][:64,64:].any() and not a["fc1_w"][64:,:64].any()
assert not a["fc2_w"][:8,64:].any() and not a["fc2_w"][8:,:64].any()
print("Front-end identity and block separation verified.")
print("sha256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
