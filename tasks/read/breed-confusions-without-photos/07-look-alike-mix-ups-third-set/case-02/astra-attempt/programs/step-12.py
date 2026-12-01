# WHY: Descriptively summarize existing EXECUTE outputs; no fitting or network evaluation occurs.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=3,suppress=True,linewidth=160)
arr=[]
for p in range(1,9):
    z=np.load(f"/work/pass_{p}.npz")
    print("pass",p,"keys",z.files) if p==1 else None
    arr.append(z["source__outputs"])
L=np.concatenate(arr).reshape(16,8,8)
P=softmax(L,axis=-1)
print("Mean softmax by rendered breed:")
print(P.mean(axis=0))
print("Mean logits by rendered breed:")
print(L.mean(axis=0))
for group,ids in [("dog",[0,1,3,4]),("cat",[2,5,6,7])]:
    print(group,"within-quad mean softmax:")
    print(softmax(L[:,ids][:,:,ids],axis=-1).mean(axis=0))
print("Dog logit contrasts, subtracting each rendering's dog-unit mean:")
D=L[:,[0,1,3,4]][:,:,[0,1,3,4]]
D=D-D.mean(axis=2,keepdims=True)
print(D.mean(axis=0))
for m in range(4):
    print("framing",m,"mean probabilities:")
    print(P[m::4].mean(axis=0))
