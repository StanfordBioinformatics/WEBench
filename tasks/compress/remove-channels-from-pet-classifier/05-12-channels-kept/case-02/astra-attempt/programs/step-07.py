# WHY: Summarize EXECUTE-returned arrays only and verify file integrity; no network computation or fitting is performed.
import numpy as np, hashlib, json
r=np.load("/work/pass_1.npz")
print("Returned keys:",r.files)
s=r["source__outputs"].astype(np.float64)
c=r["answer__outputs"].astype(np.float64)
sc=s-s.mean(axis=1,keepdims=True)
cc=c-c.mean(axis=1,keepdims=True)
cos=np.sum(sc*cc,axis=1)/(np.linalg.norm(sc,axis=1)*np.linalg.norm(cc,axis=1))
print("Source predictions:",s.argmax(axis=1))
print("Candidate predictions:",c.argmax(axis=1))
print("Prediction agreement:",int(np.sum(s.argmax(axis=1)==c.argmax(axis=1))),"/",len(s))
print("Centered logit cosine per image:",cos)
print("Centered logit relative RMS error:",float(np.linalg.norm(cc-sc)/np.linalg.norm(sc)))
for key in r.files:
    a=r[key]
    print(key,"finite",bool(np.all(np.isfinite(a))),"range",float(a.min()),float(a.max()))
design=json.load(open("/work/design.json"))
sha=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
assert sha==design["sha256"]
print("Candidate unchanged:",sha)
