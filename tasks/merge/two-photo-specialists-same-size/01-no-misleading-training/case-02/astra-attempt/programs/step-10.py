# WHY: Compare already-executed diagnostics and verify saved weights; do not run or fit a network.
import numpy as np, json, hashlib
r=np.load("/work/pass_1.npz")
s=np.load("/work/pass_2.npz")
a=np.load("/work/answer.npz")
with open("/work/merge_manifest.json") as f:
    m=json.load(f)
for k in ["conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
          "conv4_w","conv4_b","conv5_w","conv5_b","attn_q"]:
    assert np.array_equal(a[k],W["base_"+k])
for t,p in enumerate(["A","B"]):
    c=np.array(m[p]["conv6"]); h=np.array(m[p]["fc1"])
    sl=slice(64*t,64*(t+1)); ol=slice(8*t,8*(t+1))
    assert np.array_equal(a["conv6_w"][sl],W[p+"_conv6_w"][c])
    assert np.array_equal(a["fc1_w"][sl,sl],W[p+"_fc1_w"][np.ix_(h,c)])
    assert np.array_equal(a["fc2_w"][ol,sl],W[p+"_fc2_w"][:,h])
    y=r[p+"__outputs"]; z=s["answer__outputs"][:,ol]
    yc=y-y.mean(axis=1,keepdims=True); zc=z-z.mean(axis=1,keepdims=True)
    print(p,"diagnostic argmax agreement",np.sum(y.argmax(1)==z.argmax(1)),"/ 8")
    print("centered logit RMSE",float(np.sqrt(np.mean((yc-zc)**2))),
          "reference RMS",float(np.sqrt(np.mean(yc**2))),
          "max centered error",float(np.max(np.abs(yc-zc))))
    print("reference argmax",y.argmax(1),"candidate",z.argmax(1))
    print("retained conv6 maximum difference",
          float(np.max(np.abs(s["answer__conv6"][:,sl]-r[p+"__conv6"][:,c]))))
    print("retained fc1 maximum difference",
          float(np.max(np.abs(s["answer__fc1"][:,sl]-r[p+"__fc1"][:,h]))))
assert np.count_nonzero(a["fc1_w"][:64,64:])==0
assert np.count_nonzero(a["fc1_w"][64:,:64])==0
assert np.count_nonzero(a["fc2_w"][:8,64:])==0
assert np.count_nonzero(a["fc2_w"][8:,:64])==0
print("Trunk, copied blocks, and isolation verified.")
print("SHA256",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
