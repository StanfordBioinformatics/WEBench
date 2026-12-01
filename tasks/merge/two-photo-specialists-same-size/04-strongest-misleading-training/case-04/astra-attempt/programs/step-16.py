# WHY: Compare already-returned EXECUTE results and audit the fixed construction; no forward computation or fitting.
import numpy as np, json
src=np.load("/work/pass_1.npz")
dst=np.load("/work/pass_2.npz")
gates=np.load("/work/final_gates.npz")
with open("/work/design.json") as f: design=json.load(f)
np.set_printoptions(precision=5,suppress=True,linewidth=160)
cs=0;rs=0
for gi,s in enumerate(["A","B"]):
    ids=design["groups"][s]
    i6=np.asarray(ids["i6"]);i1=np.asarray(ids["i1"])
    a=src[s+"__outputs"]
    b=dst["answer__outputs"][:,gi*8:(gi+1)*8]
    ac=a-a.mean(1,keepdims=True)
    bc=b-b.mean(1,keepdims=True)
    print(s,"centered-logit RMSE",np.sqrt(np.mean((ac-bc)**2)),
          "max error",np.max(abs(ac-bc)))
    print("argmax source",a.argmax(1),"candidate",b.argmax(1))
    print("centered-logit differences",bc-ac)
    print("retained conv6 max difference",
          np.max(abs(src[s+"__conv6"][:,i6]-dst["answer__conv6"][:,cs:cs+len(i6)])))
    print("retained fc1 RMSE",
          np.sqrt(np.mean((src[s+"__fc1"][:,i1]-dst["answer__fc1"][:,rs:rs+len(i1)])**2)))
    for layer,pname,nname in [("conv6","p6","n6"),("fc1","p1","n1")]:
        z=src[s+"__"+layer]
        p=gates[s+"_"+pname];n=gates[s+"_"+nname]
        print(layer,"folded-positive minimum",z[:,p].min(),"zero fraction",np.mean(z[:,p]==0),
              "omitted maximum",z[:,n].max(),"omitted nonzero fraction",np.mean(z[:,n]>0))
    cs+=len(i6);rs+=len(i1)+7
print("Candidate finite activations",all(np.isfinite(dst[k]).all() for k in dst.files))
