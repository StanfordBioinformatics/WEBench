# WHY: Save the observed counterexample and bound floating-point error uniformly over the box, without evaluating any network at a point.
import numpy as np,pickle
point=np.load("/work/diff_batch_01.npy")[4].astype(np.float64)
assert point.shape==(16,) and np.all(np.abs(point)<=1)
out={"verdict":np.array([0.],dtype=np.float64),"x":point}
for p in ["a","b"]:
    out[p+"_kind"]=np.zeros((3,256),dtype=np.float64)
    out[p+"_group"]=np.zeros((3,256),dtype=np.float64)
    out[p+"_scale"]=np.ones((3,256),dtype=np.float64)
np.savez("/work/answer.npz",**out)
print("Counterexample x:",[float(v) for v in point])
P=np.load("/work/pass_5.npz")
print("Pass 5 saved keys:",P.files)
for k in P.files:
    if "outputs" in k:
        print(k,"fifth output",np.asarray(P[k]).reshape(-1)[4])
D=np.load("/work/weights_copy.npz")
with open("/work/symbolic.pkl","rb") as f:S=pickle.load(f)
error_bounds={}
for ni,n in enumerate("AB"):
    # M and error are global componentwise bounds, not activations at a point.
    M=np.ones(16); error=np.zeros(16)
    for l in range(1,5):
        aw=np.abs(D[f"{n}_W{l}"]); ab=np.abs(D[f"{n}_b{l}"])
        fanin=aw.shape[1]
        q=2*fanin+10
        gamma=q*2.**-52/(1-q*2.**-52)
        error=(aw@error+gamma*(aw@(M+error)+ab))*(1+1e-8)
        if l<4:
            info=S["info"][l-1]
            M=np.array([max(0,float(hi)/2**info["shift"])
                        for lo,hi in info["bounds"][ni]])*(1+1e-8)
    error_bounds[n]=float(error[0])
print("Conservative whole-box float64 error estimates:",error_bounds)
print("Combined bound:",sum(error_bounds.values()))
