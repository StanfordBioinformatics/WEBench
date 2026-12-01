# WHY: Save the EXECUTE-verified LP witness in the required answer schema; no network is evaluated here.
import numpy as np
x=np.load("/work/execute_discrepancy_batch1.npy")[0].astype(np.float64)
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1)
answer={"verdict":np.array([0.0],dtype=np.float64),"x":x}
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
print("x =",repr(x.tolist()))
with np.load("/work/pass_2.npz") as p:
    print("Pass 2 saved fields:",p.files)
    for key in p.files:
        if "outputs" in key:
            print(key,"first result:",p[key].reshape(-1)[0])
print("Reported Pass 2 absolute difference:",
      abs(1482.7547150131395-1481.5920184382521))
print("Answer fields:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
