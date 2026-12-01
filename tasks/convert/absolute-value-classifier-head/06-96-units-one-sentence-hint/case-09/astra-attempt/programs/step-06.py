# WHY: Analyze outputs and activations already returned by EXECUTE; no network is run and no weights are fitted.
import numpy as np, json
p=np.load("/work/pass_1.npz")
print("saved keys",p.files)
f=p["source__outputs"]
g=p["answer__outputs"]
N=2.407997738145731
err=np.sqrt(np.mean((g-f)**2,axis=1))
print("per-vector relative errors",err/N)
print("relative RMS",np.sqrt(np.mean(err**2))/N)
print("class agreement",np.sum(f.argmax(1)==g.argmax(1)),"/",len(f))
D=json.load(open("/work/design.json"))
hidden=p["source__hidden"]
print("linearized unit signs (min,max) in this pass")
for i in D["linearized_units"]:
    print(i,hidden[:,i].min(),hidden[:,i].max())
print("source logits range",f.min(),f.max())
