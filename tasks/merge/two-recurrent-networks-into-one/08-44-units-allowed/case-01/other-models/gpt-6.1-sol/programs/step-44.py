# WHY: Compare pre-existing candidates using saved EXECUTE outputs, without changing or fitting any weights.
import numpy as np
Y={p:np.concatenate([np.load(f"/work/pass_{i}.npz")[p+"__outputs"] for i in range(3,15)]) for p in ["A","B"]}
H={name:np.concatenate([np.load(f"/work/pass_{i}.npz")["candidate_"+name+"__outputs"] for i in range(21,33)]) for name in ["strict","sensitivity"]}
H["static"]=np.concatenate([np.load(f"/work/pass_{i}.npz")["answer__outputs"] for i in range(15,21)])
saved={}
for name,h in H.items():
    print("\nDESIGN",name)
    for ip,p in enumerate(["A","B"]):
        for lo,label in [(0,"E"),(192,"F")]:
            y=Y[p][:,lo:]
            err=h[:,lo:,4*ip:4*ip+4]-y
            num=np.sum(err**2,axis=(1,2))
            den=np.sum((y-y.mean((0,1)))**2,axis=(1,2))
            r=num.mean()/den.mean()
            se=np.std(num-r*den,ddof=1)/(np.sqrt(len(num))*den.mean())
            upper=np.sqrt(r+1.959963984540054*se)
            print(p,label,"estimate",np.sqrt(r),"upper95",upper)
            saved[f"{name}_{p}_{label}"]=np.array([np.sqrt(r),upper])
            if label=="E":
                order=np.argsort(num)[-5:][::-1]
                print("largest sequence SSEs:",list(zip(order.tolist(),num[order].round(5).tolist())))
                print("error quantiles",np.quantile(np.sqrt(num/(256*4)),[.5,.9,.95,.99,1]))
np.savez("/work/comparison_metrics.npz",**saved)
