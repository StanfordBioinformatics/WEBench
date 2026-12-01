# WHY: Repair JSON metadata and create the predeclared validation inputs;
# this block neither changes weights nor evaluates a network.
import numpy as np, json, hashlib
active=[0,1,3,4,5,6,7,8,9,10,14,18,21,25,28,29,30,31,32,35,37,38,39]
with open("/work/design.json","w") as f:
    json.dump({"active":active,"analog_scale":2.0**-16,
               "count_scale":2.0**-12,"K":128.0,
               "horizon":256,"counter_error_bound":0.0703125},f,indent=2)
rng=np.random.default_rng(712367)
for batch in range(2):
    x=np.empty((8,256,3),dtype=np.float64)
    x[:,:,:2]=2*rng.integers(0,2,size=(8,256,2))-1
    x[:,:,2]=(2*rng.integers(0,128,size=(8,256))-127)/128
    np.save(f"/work/random{batch}.npy",x)
x=np.empty((8,256,3),dtype=np.float64)
sign_pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]],dtype=float)
for i in range(4):
    x[i,:,:2]=sign_pairs[i]
    x[i,:,2]=1.0 if i%2 else -1.0
for i in range(4,8):
    t=np.arange(256)
    x[i,:,:2]=sign_pairs[(t//(i-3))%4]
    x[i,:,2]=np.where(t%2,127/128,-127/128)
x[7,:,:2]=1.0
x[7,0,:2]=-1.0
np.save("/work/structured.npy",x)
print("Validation batches ready.")
print("Candidate SHA256:",hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest())
