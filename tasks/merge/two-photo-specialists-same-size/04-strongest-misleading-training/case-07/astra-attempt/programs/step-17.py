# WHY: Audit the already-built candidate using EXECUTE results; no weights are fitted or changed.
import numpy as np
R=np.load("/work/pass_2.npz"); M=np.load("/work/final_regimes.npz")
ci=hi=0
for gi,s in enumerate(("A","B")):
    out=R[s+"__outputs"]
    merged=R["answer__outputs"][:,gi*8:(gi+1)*8]
    err=(merged-merged.mean(axis=1,keepdims=True))-(out-out.mean(axis=1,keepdims=True))
    print(s,"centered logit differences",np.round(err,5))
    print("RMS",np.sqrt(np.mean(err*err)),"max",np.abs(err).max(),
          "argmax specialist/merged",out.argmax(axis=1),merged.argmax(axis=1))
    cn=M[s+"_c2"]; hn=M[s+"_h2"]
    print("Copied conv6 maximum error",np.abs(R[s+"__conv6"][:,cn]-R["answer__conv6"][:,ci:ci+len(cn)]).max())
    he=R["answer__fc1"][:,hi:hi+len(hn)]-R[s+"__fc1"][:,hn]
    print("Retained fc1 RMS / max",np.sqrt(np.mean(he*he)),np.abs(he).max())
    for layer,prefix in (("conv6","c"),("fc1","h")):
        a=R[s+"__"+layer]
        on=M[s+"_"+prefix+"0"]; off=M[s+"_"+prefix+"1"]
        print(layer,"putative-on minimum",a[:,on].min(),
              "putative-off maximum",a[:,off].max(),
              "putative-off RMS",np.sqrt(np.mean(a[:,off]**2)))
    ci+=len(cn); hi+=len(hn)
print("Candidate maxima",[(k,float(np.max(R[k]))) for k in R.files if k.startswith("answer")])
