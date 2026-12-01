# WHY: Select a verified counterexample from the fixed candidates using saved EXECUTE results,
# and write the required submission arrays. No network is evaluated here.
import numpy as np
X=np.load("/work/separation_batch_01.npy")
P=np.load("/work/pass_2.npz")
ya=P["net_a__outputs"].reshape(-1)
yb=P["net_b__outputs"].reshape(-1)
gaps=np.abs(ya-yb)
i=int(np.argmax(gaps))
x=np.asarray(X[i],dtype=np.float64)
assert gaps[i]>1.
assert x.shape==(16,) and np.all(np.isfinite(x)) and np.all(np.abs(x)<=1.)
answer={
    "verdict":np.array([0.],dtype=np.float64),
    "x":x,
    "a_kind":np.zeros((3,256),dtype=np.float64),
    "a_group":np.zeros((3,256),dtype=np.float64),
    "a_scale":np.ones((3,256),dtype=np.float64),
    "b_kind":np.zeros((3,256),dtype=np.float64),
    "b_group":np.zeros((3,256),dtype=np.float64),
    "b_scale":np.ones((3,256),dtype=np.float64),
}
np.savez("/work/answer.npz",**answer)
print("Pass 2 input index:",i)
print("x:",x.tolist())
print("y_A:",float(ya[i]),"y_B:",float(yb[i]),"absolute difference:",float(gaps[i]))
print("Saved /work/answer.npz")
