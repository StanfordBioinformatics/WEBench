# WHY: Inspect source tensor statistics and weight-only structure to identify analytic compression opportunities.
import numpy as np
from scipy.linalg import svdvals
print(type(W))
for key in sorted(W.keys()):
    a=np.asarray(W[key])
    print(key, a.shape, "min/max",a.min(),a.max(),"norm",np.linalg.norm(a),
          "zeros",np.count_nonzero(a==0))
for p in ["A","B"]:
    print("\nSOURCE",p)
    for name in ["W_ih","W_hh","V"]:
        s=svdvals(W[p+"_"+name])
        print(name,"singular",np.round(s,6))
    for g in range(3):
        print("gate",g,"ih row norm",np.round(np.linalg.norm(W[p+"_W_ih"][g*64:(g+1)*64],axis=1),4))
        print("gate",g,"hh row norm",np.round(np.linalg.norm(W[p+"_W_hh"][g*64:(g+1)*64],axis=1),4))
