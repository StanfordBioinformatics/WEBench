# WHY: Compare fixed candidates against saved EXECUTE outputs; this calculation does not change weights.
import numpy as np
P=np.load("/work/pass_1.npz"); C=np.load("/work/pass_2.npz")
for key in C.files:
    yhat=C[key]
    print(key)
    for ip,p in enumerate(["A","B"]):
        y=P[p+"__outputs"][:4]
        for lo in [0,192]:
            ref=y[:,lo:]; est=yhat[:,lo:,ip*4:(ip+1)*4]
            e=est-ref; den=np.sum((ref-ref.mean((0,1)))**2)
            num=np.sum(e**2)
            print(p, "all" if lo==0 else "final", "NRMSE",np.sqrt(num/den),
                  "per-output RMSE",np.sqrt(np.mean(e**2,axis=(0,1))))
