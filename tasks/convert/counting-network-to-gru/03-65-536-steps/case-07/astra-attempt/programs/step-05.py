# WHY: Analyze only saved EXECUTE results; compare the fixed candidate with the source.
import numpy as np,json
R=np.load("/work/pass_1.npz")
print("Saved keys:",R.files)
D=json.load(open("/work/design.json"))
p={s:i for i,s in enumerate(D["labels"])}
S=np.load("/work/normalized_source.npz")
ix={s:i for i,s in enumerate(S["names"].tolist())}
ys=R["source__outputs"]; yg=R["answer__outputs"]
err=np.abs(ys-yg)
print("Maximum output error:",err.max())
print("Per output:",err.max(axis=(0,1)))
print("Per sequence:",err.max(axis=(1,2)))
print("RMS:",np.sqrt(np.mean((ys-yg)**2)))
print("Steps exceeding 1e-4:",np.count_nonzero(np.max(err,axis=2)>1e-4))
hs=R["source__state"]/S["scales"][None,None,:]
hg=R["answer__state"]
for name in D["labels"][:14]+["pulseA","pulseB"]:
    print(name,"state error",np.max(np.abs(hs[:,:,ix[name]]-hg[:,:,p[name]])))
for q,pulse,count,mod,eps in [
    ("qA","pulseA","countA",64,2e-4),("qB","pulseB","countB",98,1.4e-4)]:
    ref=hs[:,:,ix[count]]-mod*hs[:,:,ix[pulse]]
    delta=hg[:,:,p[q]]/eps-ref
    print(q,"decoded difference range",delta.min(),delta.max(),
          "source pulse count",np.sum(hs[:,:,ix[pulse]],axis=1).tolist())
for j in range(6):
    ref=hs[:,:,ix[f"plus{j}"]]-hs[:,:,ix[f"minus{j}"]]
    print("delay",j,"decoded error",np.max(np.abs(hg[:,:,p[f"delay{j}"]]/D["alpha"]-ref)))
for reg,tag in [("reg0","0"),("regA","A"),("regB","B")]:
    ref=(hs[:,:,ix[f"hold{tag}_plus"]]+hs[:,:,ix[f"load{tag}_plus"]]
         -hs[:,:,ix[f"hold{tag}_minus"]]-hs[:,:,ix[f"load{tag}_minus"]])
    print(reg,"decoded error",np.max(np.abs(hg[:,:,p[reg]]/D["alpha"]-ref)))
