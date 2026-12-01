# WHY: Summarize preactivation margins returned by EXECUTE; subtracting the known diagnostic bias does not run a network.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
out={}
for p in ["A","B"]:
    c=np.concatenate([np.load(f"/work/pass_{j}.npz")[f"diag_{p}_conv6__conv6"] for j in range(2,10)])-64
    h=np.concatenate([np.load(f"/work/pass_{j}.npz")[f"diag_{p}_fc1__fc1"] for j in range(2,10)])-64
    assert np.min(c)>-64 and np.min(h)>-64
    out[p+"_conv6"]=c; out[p+"_fc1"]=h
    cf=c.transpose(1,0,2,3).reshape(128,-1)
    print("\n",p,"conv6: index, mean, std, q05, median, q95, positive fraction")
    tab=np.column_stack([np.arange(128),cf.mean(1),cf.std(1),np.quantile(cf,.05,axis=1),
                         np.median(cf,axis=1),np.quantile(cf,.95,axis=1),np.mean(cf>0,axis=1)])
    for start in range(0,128,32): print(tab[start:start+32])
np.savez("/work/sign_measurements.npz",**out)
