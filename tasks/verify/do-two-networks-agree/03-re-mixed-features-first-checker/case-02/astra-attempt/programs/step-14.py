# WHY: Save the already-tested counterexample from Pass 4 in the required submission schema; no network is evaluated.
import numpy as np

x=np.load("/work/gap_batch_2.npy")[1].astype(np.float64)
assert x.shape==(16,) and np.all(np.abs(x)<=1)
answer={"verdict":np.array([0.0],dtype=np.float64),"x":x}
for n in ("a","b"):
    answer[n+"_kind"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_group"]=np.zeros((3,256),dtype=np.float64)
    answer[n+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**answer)
np.save("/work/final_witness.npy",x[None,:])
print("Counterexample:",x.tolist())
print("Pass 4 output difference:",abs(-190.53408157212016-(-192.31920273838477)))
print("Saved arrays:",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
