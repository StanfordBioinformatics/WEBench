# WHY: Summarize EXECUTE results and compare with static weight norms, without fitting to the responses.
import numpy as np
w=np.load("/work/weights.npz")
print("saved keys",np.load("/work/pass_1.npz").files)
def out(p):
    z=np.load(f"/work/pass_{p}.npz")
    return z[z.files[0]].reshape(-1,16)
a=np.concatenate([out(p) for p in range(1,10)])
np.save("/work/observed_1_9.npy",a)
F=w["fc2_w"]-w["fc2_w"].mean(0)
C={i:w[f"conv{i}_w"].sum((2,3)) for i in range(1,7)}
C4=np.load("/work/static.npz")["C4"]
P=F@w["fc1_w"]@C[6]@C[5]@(np.eye(96)+.5*C4)@C[3]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("class | fc2 norm | fc2*fc1 norm | static path norm | response mean | response sd | max margin | wins")
b=a-a.mean(1,keepdims=True)
mar=a-np.max(a[:,:,None]+np.eye(16)[None,:,:]*-1e6,axis=1)
table=np.column_stack([np.arange(16),np.linalg.norm(F,axis=1),
np.linalg.norm(F@w["fc1_w"],axis=1),np.linalg.norm(P,axis=1),
b.mean(0),b.std(0),mar.max(0),np.bincount(a.argmax(1),minlength=16)])
print(table)
for name,aa in [("portraits",a[:48]),("textures",a[48:])]:
    print(name,"wins",np.bincount(aa.argmax(1),minlength=16))
    print(name,"max logits",aa.max(0))
    print(name,"sd",aa.std(0))
q=a[:48].reshape(3,16,16)
print("portrait own logits avg",np.diagonal(q,axis1=1,axis2=2).mean(0))
print("portrait own margins avg",(np.diagonal(q,axis1=1,axis2=2)-np.max(q-np.eye(16)[None]*1e6,axis=2)).mean(0))
