# WHY: Summarize only EXECUTE-returned logits, keeping probe families distinct.
import numpy as np
from scipy.special import softmax
mapping={1:0,2:16,3:17,4:6,5:18,6:19}
np.savez("/work/pass_map.npz",passes=np.array(list(mapping)),batches=np.array(list(mapping.values())))
Z=[];I=[]
for p,b in mapping.items():
 f=np.load(f"/work/pass_{p}.npz");print("pass",p,"keys",f.files)
 z=f["source__outputs"];Z.append(z);I.extend(range(16*b,16*b+16))
Z=np.concatenate(Z);I=np.array(I)
meta=np.load("/work/probe_meta.npz");kind=meta["kind"][I];lab=meta["label"][I]
for k in ["texture","portrait"]:
 z=Z[kind==k];pr=softmax(z,axis=1);y=z.argmax(1)
 oth=np.stack([np.max(np.delete(z,j,axis=1),axis=1) for j in range(16)],axis=1)
 print("\n",k,": class | wins | mean logit centered | mean P | max P | max margin")
 for j in range(16):
  print(j,np.sum(y==j),round(float((z-z.mean(1,keepdims=True))[:,j].mean()),2),
        round(float(pr[:,j].mean()),4),round(float(pr[:,j].max()),4),
        round(float((z-oth)[:,j].max()),2))
z=Z[kind=="portrait"];l=lab[kind=="portrait"];p=softmax(z,axis=1)
print("\nOwn prototype: class | wins | mean P | max P | mean logit")
for j in range(16):
 a=z[l==j];q=p[l==j]
 print(j,int(np.sum(a.argmax(1)==j)),round(float(q[:,j].mean()),4),
       round(float(q[:,j].max()),4),round(float(a[:,j].mean()),2))
