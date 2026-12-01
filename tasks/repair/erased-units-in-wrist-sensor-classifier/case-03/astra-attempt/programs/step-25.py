# WHY: Reconstruct and verify the initialization tensors from the exact seed match, then analyze learned weight increments.
import numpy as np
z=np.load("/work/weights.npz")
seed=int(np.load("/work/init_seed_match.npz")["seed"])
raw=np.random.RandomState(seed).randint(0,2**32,size=54456,dtype=np.uint32)
u=(raw&np.uint32(0xffffff)).astype(float)/2**24
shapes=[("W1",(320,96),96),("b1",(320,),96),("W2",(16,320),320),("b2",(16,),320),
        ("W3",(320,16),16),("b3",(320,),16),("W4",(40,320),320),("b4",(40,),320)]
variants={}
for mode in ["float_fused","float_separate","double_bounds"]:
    out={};pos=0
    for name,shape,fan in shapes:
        n=int(np.prod(shape));v=u[pos:pos+n];bd=1/np.sqrt(fan);bf=np.float32(bd)
        if mode=="float_fused":
            vals=(v*float(np.float32(2*bf))-float(bf)).astype(np.float32)
        elif mode=="float_separate":
            vals=(v.astype(np.float32)*np.float32(2*bf)-bf).astype(np.float32)
        else: vals=(v*(2*bd)-bd).astype(np.float32)
        out[name]=vals.astype(float).reshape(shape);pos+=n
    variants[mode]=out
    print(mode,"dead W3 row exact",np.sum(out["W3"][63]==z["W3"][63]),
          "dead W4 column exact",np.sum(out["W4"][:,63]==z["W4"][:,63]),
          "max W4 dead-column difference",np.max(np.abs(out["W4"][:,63]-z["W4"][:,63])))
mode=max(variants,key=lambda m:np.sum(variants[m]["W4"][:,63]==z["W4"][:,63]))
init=variants[mode]
np.savez("/work/initialization.npz",**init,seed=np.array(seed),rounding=np.array(mode))
good=np.flatnonzero(np.linalg.norm(z["W2"],axis=1)>1)
for name,shape,fan in shapes:
    idx=good if name in ["W2","b2"] else slice(None)
    x=init[name][idx];y=z[name][idx]
    print(name,"init correlation",round(np.corrcoef(x.ravel(),y.ravel())[0,1],4),
          "increment rms",round(np.sqrt(np.mean((y-x)**2)),5),
          "init-to-final slope",round(np.sum(x*y)/np.sum(x*x),3))
A=z["W1"]-init["W1"];a=z["b1"]-init["b1"]
B=z["W2"]-init["W2"];C=z["W3"]-init["W3"];c=z["b3"]-init["b3"]
lost=z["lost_units"].astype(int);B[lost]=0
ix=np.triu_indices(len(good),1);ik=np.triu_indices(320,1)
def co(x,y):return np.corrcoef(x.ravel(),y.ravel())[0,1]
print("increment row Gram correlation",co((B[good]@B[good].T)[ix],(C[:,good].T@C[:,good])[ix]))
print("increment column Gram correlation",co((B[good].T@B[good])[ik],(A@A.T)[ik]))
print("increment column norm correlation",co(np.sum(B[good]**2,axis=0),np.sum(A*A,axis=1)))
print("increment bias anchor correlation",co(B[good]@a,C[:,good].T@c))
print("lost initialization biases",init["b2"][lost])
print("increment W2 norms",np.linalg.norm(B[good],axis=1))
print("increment W3 norms",np.linalg.norm(C,axis=0))
