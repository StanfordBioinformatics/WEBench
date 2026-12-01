# WHY: Compare completed candidates' EXECUTE results descriptively, without fitting or changing weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=170)
p=np.load("/work/pass_1.npz"); q=np.load("/work/pass_2.npz")
for off,s in enumerate(("A","B")):
    original=p[s+"__outputs"]
    print("\nGroup",s)
    print("specialist predictions",original.argmax(axis=1))
    for name in ("diag_"+s,"answer"):
        pred=q[name+"__outputs"][:,off*8:(off+1)*8]
        err=(pred-pred.mean(axis=1,keepdims=True))-(original-original.mean(axis=1,keepdims=True))
        print(name,"predictions",pred.argmax(axis=1),"centered-logit RMSE",
              np.sqrt(np.mean(err**2)),"max error",np.max(np.abs(err)))
        print("centered errors\n",err)
    h=p[s+"__fc1"]; dh=q["diag_"+s+"__fc1"]
    print("conv6 quotient's fc1 error RMS",np.sqrt(np.mean((h-dh)**2)))
