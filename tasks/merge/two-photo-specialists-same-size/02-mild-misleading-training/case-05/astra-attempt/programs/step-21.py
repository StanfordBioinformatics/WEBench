# WHY: Verify numerical wiring of the completed merge using saved EXECUTE results; no fitting or revision.
import numpy as np
src=np.load("/work/pass_1.npz"); dst=np.load("/work/pass_3.npz")
m=np.load("/work/final_supports.npz")
co=ho=0
for j,s in enumerate(["A","B"]):
    ci=m[s+"_conv6"]; hi=m[s+"_fc1"]
    g0=src[s+"__pooled"][:,ci]
    g1=dst["answer__pooled"][:,co:co+len(ci)]
    h0=src[s+"__fc1"][:,hi]
    h1=dst["answer__fc1"][:,ho:ho+len(hi)]
    y0=src[s+"__outputs"]
    y1=dst["answer__outputs"][:,8*j:8*j+8]
    e=(y1-y1.mean(1,keepdims=True))-(y0-y0.mean(1,keepdims=True))
    print(s,"retained pooled max difference",float(np.max(abs(g0-g1))))
    print(s,"retained fc1 RMS difference",float(np.sqrt(np.mean((h0-h1)**2))))
    print(s,"diagnostic centered-logit RMS difference",float(np.sqrt(np.mean(e**2))))
    print(s,"source/candidate diagnostic argmax",y0.argmax(1),y1.argmax(1))
    co+=len(ci); ho+=len(hi)
print("All EXECUTE outputs finite:",all(np.isfinite(dst[k]).all() for k in dst.files))
print("No natural photographs or labels were tested.")
