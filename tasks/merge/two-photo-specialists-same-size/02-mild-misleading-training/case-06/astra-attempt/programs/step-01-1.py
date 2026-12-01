# WHY: Inspect only supplied weights for scale, sparsity, changes from BASE, and linear structure.
import numpy as np
print("keys:", list(W.keys()))
for prefix in ["base", "A", "B"]:
    print("\n",prefix)
    for name in ["conv6_w","conv6_b","fc1_w","fc1_b","fc2_w","fc2_b"]:
        a=np.asarray(W[prefix+"_"+name])
        print(name, a.shape, "norm",float(np.linalg.norm(a)), "min/max",float(a.min()),float(a.max()),
              "frac<1e-6",float(np.mean(np.abs(a)<1e-6)))
        if name in ["conv6_w","fc1_w"]:
            m=a.reshape(a.shape[0],-1)
            norms=np.linalg.norm(m,axis=1)
            sv=np.linalg.svd(m,compute_uv=False)
            print(" row norms quantiles", np.quantile(norms,[0,.1,.25,.5,.75,.9,1]))
            print(" singulars",sv[[0,7,15,31,63,95,111,127]])
            if prefix!="base":
                b=W["base_"+name]
                print(" delta norm", np.linalg.norm(a-b), "cos base",np.sum(a*b)/(np.linalg.norm(a)*np.linalg.norm(b)))
print("attn norm",np.linalg.norm(W["base_attn_q"]))
np.savez("/work/source_weights.npz",**{k:np.array(v) for k,v in W.items()})
