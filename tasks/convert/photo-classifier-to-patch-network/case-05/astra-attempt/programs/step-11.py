# WHY: Assemble the independently runnable submission from the stated weight-only
# design and prepare fixed numerical probes, without evaluating any network.
import numpy as np
import hashlib,json
w=np.load("/work/source_weights.npz")
c=np.load("/work/centering.npz")
f=np.load("/work/folding.npz")
front=np.load("/work/patch_front.npz")
A=w["fc1_w"]@f["J"]
answer={
    "E":front["E"],"P":front["P"],"M":front["M"],"m":front["m"],
    "G":np.concatenate([.5*A,.5*A],axis=1),
    "gb":w["fc1_w"]@(f["gcenter"]-f["J"]@c["mu2"])+w["fc1_b"],
    "O":w["fc2_w"],"ob":w["fc2_b"]
}
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
assert sum(v.size for v in answer.values())==66824
assert all(np.isfinite(v).all() for v in answer.values())
np.savez("/work/answer.npz",**answer)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("frozen answer SHA256",digest)
for k,v in answer.items():
    print(k,v.shape,v.dtype,"norm",float(np.linalg.norm(v)),"maxabs",float(np.max(np.abs(v))))
# Fixed probes are only for EXECUTE, never for fitting or selecting weights.
yy,xx=np.mgrid[:64,:64]
probes=np.zeros((8,3,64,64),dtype=np.float32)
probes[1]=-2
probes[2]=2
probes[3,0]=2*(xx/63)-1
probes[3,1]=2*(yy/63)-1
probes[3,2]=probes[3,0]-probes[3,1]
probes[4]=np.where(xx<32,-1.5,1.5)
probes[5]=1.5*np.cos(2*np.pi*xx/8)*np.cos(2*np.pi*yy/12)
probes[6]=2*np.exp(-((xx-31.5)**2+(yy-31.5)**2)/(2*14**2))-1
probes[7]=100*((xx+yy)%2*2-1)
np.save("/work/numerical_probes.npy",probes.reshape(8,-1))
record={
    "sha256":digest,
    "design":"Weight-only bias centering, PSD metric inferred from conv1 norms, "
             "within-channel translated-filter coalescence, paired conv2 hinges, "
             "Gaussian-metric affine folding of conv3..conv6 and attention, original fc head.",
    "fitted_behavior":False,
    "photograph_tests":0,
    "uncertainties":["Gaussian/spatial approximations", "architecture-loss error",
                     "private-photo agreement not measured"]
}
open("/work/design_record.json","w").write(json.dumps(record,indent=2))
