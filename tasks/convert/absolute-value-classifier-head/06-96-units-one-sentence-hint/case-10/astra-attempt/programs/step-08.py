# WHY: Analyze EXECUTE pass 1 results without evaluating a network or fitting weights.
import numpy as np
p=np.load("/work/pass_1.npz")
print("saved keys",p.files)
y=p["source__outputs"]; yh=p["answer__outputs"]
err=np.sqrt(np.mean((yh-y)**2,axis=1))
N=2.4444730404703066
print("relative per-vector RMS",err/N)
print("relative RMS",np.sqrt(np.mean(err**2))/N)
print("class matches",np.argmax(y,axis=1)==np.argmax(yh,axis=1))
pos=np.load("/work/design.npz")["positive"]
h=p["source__hidden"]
print("affine-approximated source units: index, minimum, maximum")
for i in pos:
    print(int(i),float(h[:,i].min()),float(h[:,i].max()))
print("source output range",y.min(),y.max())
