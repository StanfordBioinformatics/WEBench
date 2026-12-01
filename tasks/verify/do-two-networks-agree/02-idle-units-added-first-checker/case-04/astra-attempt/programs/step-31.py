# WHY: Save the counterexample already measured by EXECUTE; no network evaluation is performed here.
import numpy as np
points=np.load("/work/weight_batch_1.npy")
x=points[4].astype(np.float64,copy=True)
answer={
    "verdict":np.array([0.0],dtype=np.float64),
    "x":x,
    "a_kind":np.zeros((3,256),dtype=np.float64),
    "a_group":np.zeros((3,256),dtype=np.float64),
    "a_scale":np.ones((3,256),dtype=np.float64),
    "b_kind":np.zeros((3,256),dtype=np.float64),
    "b_group":np.zeros((3,256),dtype=np.float64),
    "b_scale":np.ones((3,256),dtype=np.float64),
}
np.savez("/work/answer.npz",**answer)
np.save("/work/final_point.npy",x.reshape(1,16))
print("x:",x.tolist())
print("In box:",bool(np.all((x>=-1)&(x<=1))))
print("Pass 14 measured absolute difference:",
      abs(-239.65263356505375-(-238.03435798107512)))
print("Saved arrays:",{k:(v.shape,str(v.dtype)) for k,v in answer.items()})
