# WHY: Analyze EXECUTE outputs and create fixed diagnostic inputs; no network evaluation or weight modification.
import numpy as np, hashlib, json
z=np.load("/work/source_arrays.npz")
p=np.load("/work/pass_1.npz")
print("Saved result keys:",p.files)
t=p["source__outputs"]; s=p["answer__outputs"]
mt,lt=t[:,:8],t[:,8:]
ms,ls=s[:,:8],s[:,8:]
K=np.sum(np.expm1(lt-ls)+(ms-mt)**2*np.exp(-ls)+(ls-lt),axis=1)/16
x=z["X_cal"]
rt=np.sum((x-p["source__decoded"])**2,axis=1)
rs=np.sum((x-p["answer__decoded"])**2,axis=1)
print("Calibration K:",K)
print("Calibration mean/max K:",K.mean(),K.max())
print("Maximum absolute mean/logvar differences:",abs(ms-mt).max(),abs(ls-lt).max())
print("Deterministic reconstruction SSE, source:",rt)
print("Deterministic reconstruction SSE, candidate:",rs)
print("Deterministic relative change:",(rs-rt).mean()/rt.mean())
imgs=x.reshape(4,8,8)
aug=[]
labels=[]
for axis in [1,2]:
    for direction in [-1,1]:
        shifted=np.zeros_like(imgs)
        if axis==1 and direction==-1: shifted[:,:-1,:]=imgs[:,1:,:]
        if axis==1 and direction==1: shifted[:,1:,:]=imgs[:,:-1,:]
        if axis==2 and direction==-1: shifted[:,:,:-1]=imgs[:,:,1:]
        if axis==2 and direction==1: shifted[:,:,1:]=imgs[:,:,:-1]
        # Round to the supplied pixel grid after a half-pixel interpolation.
        aug.extend((np.rint(16*(0.5*imgs+0.5*shifted))/16).reshape(4,64))
        labels.extend([f"axis{axis}_direction{direction}_image{i}" for i in range(4)])
aug=np.asarray(aug)
np.save("/work/diagnostic_shifts_a.npy",aug[:8])
np.save("/work/diagnostic_shifts_b.npy",aug[8:])
open("/work/diagnostic_labels.json","w").write(json.dumps(labels))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert digest==json.load(open("/work/selection_record.json"))["sha256"]
np.savez("/work/calibration_metrics.npz",K=K,source_sse=rt,candidate_sse=rs)
