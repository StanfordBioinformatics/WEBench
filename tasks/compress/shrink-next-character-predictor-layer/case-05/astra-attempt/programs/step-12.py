# WHY: Analyze already-returned EXECUTE logits and verify the frozen submission hash; no fitting or network execution.
import numpy as np
from scipy.special import logsumexp
import hashlib,json
all_s=[];all_c=[]
for i in [1,2]:
    z=np.load(f"/work/pass_{i}.npz",allow_pickle=False)
    print("pass",i,"keys",z.files)
    s=np.asarray(z["source__outputs"],float)
    c=np.asarray(z["answer__outputs"],float)
    all_s.append(s); all_c.append(c)
    ls=s-logsumexp(s,axis=-1,keepdims=True)
    lc=c-logsumexp(c,axis=-1,keepdims=True)
    kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
    agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
    print("agreement",float(agree.mean()),"mean KL",float(kl.mean()),"per-input KL",kl)
s=np.concatenate(all_s);c=np.concatenate(all_c)
ls=s-logsumexp(s,axis=-1,keepdims=True)
lc=c-logsumexp(c,axis=-1,keepdims=True)
kl=np.sum(np.exp(ls)*(ls-lc),axis=-1)
agree=np.argmax(s,axis=-1)==np.argmax(c,axis=-1)
print("combined inputs",len(agree),"agreement",float(agree.mean()),"mean KL",float(kl.mean()))
manifest=json.load(open("/work/submission_manifest.json"))
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("submission hash unchanged",digest==manifest["sha256"])
