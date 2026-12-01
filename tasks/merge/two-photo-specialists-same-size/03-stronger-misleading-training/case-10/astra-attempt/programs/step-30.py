# WHY: Report the fixed candidate's EXECUTE comparison and verify algebraic carrier cancellation, without tuning.
import numpy as np, json
P=np.load("/work/pass_12.npz")
D=np.load("/work/answer.npz")
Z=np.load("/work/source_weights.npz")
A=np.load("/work/merge_algebra.npz")
R=json.load(open("/work/merge_design.json"))
for si,p in enumerate(["A","B"]):
    ref=P[p+"__outputs"]
    got=P["answer__outputs"][:,8*si:8*(si+1)]
    diff=(got-got.mean(1,keepdims=True))-(ref-ref.mean(1,keepdims=True))
    print(p,"centered logit RMSE",float(np.sqrt(np.mean(diff**2))),
          "max abs",float(np.max(np.abs(diff))),
          "argmax agreement",int(np.sum(got.argmax(1)==ref.argmax(1))),"/",len(ref))
nh=R["fc1_nonlinear_units"]; r1=sum(R["fc1_affine_ranks"])
U=A["Uout"]
enc=D["fc2_w"][:,nh:]@D["fc1_w"][nh:]
latent=D["fc1_w"][nh:nh+r1]-D["fc1_w"][-1]
print("Final affine carrier identity error",float(np.max(np.abs(enc-U@latent))))
n6=R["conv6_nonlinear_units"]; r6=R["conv6_affine_rank"]
recovered=(D["conv6_w"][n6:n6+r6]-D["conv6_w"][-1]).reshape(r6,-1)
print("Conv6 carrier identity error",float(np.max(np.abs(recovered-A["basis"]))))
unchanged=[f"conv{i}_{s}" for i in range(1,6) for s in ["w","b"]]+["attn_q"]
print("Frozen trunk and attention preserved",all(np.array_equal(D[k],Z["base_"+k]) for k in unchanged))
print("All finite float64",all(D[k].dtype==np.float64 and np.isfinite(D[k]).all() for k in D.files))
print("Candidate unchanged.")
