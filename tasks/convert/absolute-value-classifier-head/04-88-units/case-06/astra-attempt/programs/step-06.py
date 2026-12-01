# WHY: Compare outputs already returned by EXECUTE; do not run either network or fit weights.
import numpy as np
R=np.load('/work/pass_1.npz')
print("returned keys",R.files)
a=R['source__outputs']; b=R['answer__outputs']
err=np.sqrt(np.mean((a-b)**2,axis=1))
print("relative RMS",np.sqrt(np.mean(err**2))/2.140378189708433)
print("relative individual errors",err/2.140378189708433)
print("class agreements",np.argmax(a,axis=1)==np.argmax(b,axis=1))
print("source output range",a.min(),a.max())
