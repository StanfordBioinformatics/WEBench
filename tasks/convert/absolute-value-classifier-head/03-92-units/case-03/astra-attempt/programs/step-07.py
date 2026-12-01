# WHY: Analyze only outputs and activations already returned by EXECUTE.
import numpy as np
R=np.load("/work/pass_1.npz")
print("keys",R.files)
y=R["source__outputs"]; yh=R["keep123__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1)); N=2.6455384546558784
print("errors",err)
print("relative RMS",np.sqrt(np.mean(err**2))/N,"max relative error",err.max()/N)
print("class matches",np.argmax(y,axis=1)==np.argmax(yh,axis=1))
h=R["source__hidden"]
S=np.load("/work/structure.npz")
for i in list(S["positive"])+list(S["negative"]):
    print("unit",i,"observed range",h[:,i].min(),h[:,i].max(),
          "positive count",np.sum(h[:,i]>0))
print("target affine-unit min",R["keep123__hidden"][:,80:].min())
