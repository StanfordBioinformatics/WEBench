# WHY: Summarize EXECUTE measurements only; no forward computations or fitting.
import numpy as np
z=np.load("/work/pass_1.npz")
d=np.load("/work/weight_diagnostics.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("keys",z.files)
for p in ["base","A","B"]:
    f=z[p+"__conv6"];h=z[p+"__fc1"]
    print("\n",p,"conv6 positive fractions per input",np.mean(f>0,axis=(1,2,3)),
          "fc1 positive counts",np.sum(h>0,axis=1))
    for l,x,axes in [("conv6",f,(0,2,3)),("fc1",h,(0,))]:
        active=np.mean(x>0,axis=axes); mx=np.max(x,axis=axes); av=np.mean(x,axis=axes)
        print(l,"dead across probes",np.where(mx==0)[0])
        print(l,"positive on every probe/position",np.where(active==1)[0])
        print(l,"maximum quantiles",np.quantile(mx,[0,.1,.25,.5,.75,.9,1]))
        print(l,"mean per unit",av)
    if p!="base":
        print("i: delta direction coefficient, conv6 positive fraction, conv6 mean, fc1 positive count, fc1 mean")
        for i in range(128):
            print(i,round(d[p+"_coeff"][i],3),round(np.mean(f[:,i]>0),3),
                  round(np.mean(f[:,i]),3),np.sum(h[:,i]>0),round(np.mean(h[:,i]),3))
