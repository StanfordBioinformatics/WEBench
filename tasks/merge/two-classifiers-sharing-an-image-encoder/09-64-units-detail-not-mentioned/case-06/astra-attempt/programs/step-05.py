# WHY: Analyze the completed EXECUTE verification of the already-built candidate; no weights are fitted or changed.
import numpy as np
R=np.load("/work/pass_1.npz")
print("Saved result keys:",R.files)
C=R["answer__outputs"]
for X,sl in (("A",slice(0,8)),("B",slice(8,17))):
    T=R[X+"__outputs"]
    error=np.abs(C[:,sl]-T)
    agree=np.argmax(C[:,sl],axis=1)==np.argmax(T,axis=1)
    print(X,"maximum absolute logit error:",error.max(),
          "prediction agreement:",int(agree.sum()),"/",len(agree))
