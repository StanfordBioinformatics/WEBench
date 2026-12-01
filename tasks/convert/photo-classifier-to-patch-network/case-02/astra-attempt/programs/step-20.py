# WHY: Summarize already-returned EXECUTE results and verify the frozen file hash; no network or fitting procedure is run.
import numpy as np, hashlib, json
p=np.load("/work/pass_1.npz")
print("result keys:",p.files)
src=p["source__outputs"]
candidate=p["answer__outputs"]
print("finite candidate logits:",bool(np.isfinite(candidate).all()))
print("synthetic argmax agreement:",int((src.argmax(-1)==candidate.argmax(-1)).sum()),"/",len(src))
expected=json.load(open("/work/frozen_sanity_record.json"))["sha256"]
actual=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("Frozen file unchanged:",actual==expected)
