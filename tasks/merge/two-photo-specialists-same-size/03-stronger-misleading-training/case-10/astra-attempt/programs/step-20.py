# WHY: Summarize sign regimes measured by EXECUTE, without fitting any coefficients or evaluating candidate quality.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
stats={}
for p in ["A","B"]:
    f=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"probe_{p}__conv6"] for i in range(2,10)])
    hshift=np.concatenate([np.load(f"/work/pass_{i}.npz")[f"probe_{p}__fc1"] for i in range(2,10)])
    assert hshift.min()>0
    z=hshift-64.0
    rate=(f>0).mean((0,2,3))
    hr=(z>0).mean(0)
    print("\n",p,"conv6 rate quantiles",np.quantile(rate,[0,.1,.25,.5,.75,.9,1]))
    print("conv6 rates sorted",np.sort(rate))
    print("fc1 rates sorted",np.sort(hr))
    print("fc1 mean/std sorted",np.sort(z.mean(0)/(z.std(0)+1e-12)))
    for lo,hi in [(0,1),(.001,.999),(.01,.99),(.025,.975),(.05,.95)]:
        print("thresholds",lo,hi,"conv6 zero/uncertain/linear",
              np.sum(rate<=lo),np.sum((rate>lo)&(rate<hi)),np.sum(rate>=hi),
              "fc1 zero/uncertain/linear",
              np.sum(hr<=lo),np.sum((hr>lo)&(hr<hi)),np.sum(hr>=hi))
    stats[p+"_conv6_rate"]=rate
    stats[p+"_fc1_rate"]=hr
    stats[p+"_fc1_zmean"]=z.mean(0)
    stats[p+"_fc1_zstd"]=z.std(0)
    stats[p+"_conv6_mean"]=f.mean((0,2,3))
    print("fc1 nonpositive throughout indices",np.flatnonzero(hr==0))
    print("fc1 positive throughout indices",np.flatnonzero(hr==1))
np.savez("/work/sign_measurements.npz",**stats)
