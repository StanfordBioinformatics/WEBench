# WHY: Audit recorded EXECUTE results and the saved file; no weights are changed or selected.
import numpy as np, json, hashlib
m=json.load(open("/work/design.json"))
r=np.load("/work/pass_3.npz")
for pi,p in enumerate(["A","B"]):
    cs=slice(64*pi,64*(pi+1)); os=slice(8*pi,8*(pi+1))
    ix=m[p]["conv6_channels"]
    print(p,"packing pooled max error",
          np.max(np.abs(r["answer__pooled"][:,cs]-r["reference_"+p+"__pooled"][:,ix])))
    print(p,"packing fc1 max error",
          np.max(np.abs(r["answer__fc1"][:,cs]-r["reference_"+p+"__fc1"][:,:64])))
    print(p,"packing output max error",
          np.max(np.abs(r["answer__outputs"][:,os]-r["reference_"+p+"__outputs"][:,os])))
for source_pass,candidate_pass,label in [(1,3,"basic probes"),(2,4,"structured probes")]:
    src=np.load(f"/work/pass_{source_pass}.npz")
    dst=np.load(f"/work/pass_{candidate_pass}.npz")
    for pi,p in enumerate(["A","B"]):
        a=src[p+"__outputs"]
        b=dst["answer__outputs"][:,8*pi:8*pi+8]
        d=(b-b.mean(1,keepdims=True))-(a-a.mean(1,keepdims=True))
        print(label,p,"argmax agreement",int(np.sum(a.argmax(1)==b.argmax(1))),"/",len(a),
              "centered-logit RMS difference",float(np.sqrt(np.mean(d*d))),
              "max centered difference",float(np.max(np.abs(d))))
        print("source predictions",a.argmax(1),"merged predictions",b.argmax(1))
answer=np.load("/work/answer.npz")
print("unchanged shared prefix",
      all(np.array_equal(answer[k],W["base_"+k]) for k in answer.files
          if k.startswith(("conv1_","conv2_","conv3_","conv4_","conv5_"))))
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
