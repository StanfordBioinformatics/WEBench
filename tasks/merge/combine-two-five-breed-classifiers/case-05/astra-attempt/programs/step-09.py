# WHY: Finalize a balanced weight-only dictionary merge, preserving lower-norm directions and anchoring kernel refinement.
from pathlib import Path
p=Path("/work/merge_weights.py")
s=p.read_text()
s=s.replace("q=(norm*downstream_importance(net,l))**2\n                q/=q.mean()",
            "q=imp.copy()\n                q/=q.mean()")
s=s.replace("ridge=.02*np.maximum(np.diag(gram),.01)",
            "ridge=.1*np.maximum(np.diag(gram),.01)")
p.write_text(s)
exec(s)
import json, hashlib
r=build("/work/answer.npz",(1.25,1.,.75),2.,1.,soft=1.,dictionary_steps=20)
Path("/work/final_design.json").write_text(json.dumps({
    "method":"balanced low-frequency affine-kernel dictionary folding",
    "metric_lengths":[1.25,1.,.75],"luminance_weight":2.,
    "importance_power":1.,"simplex_neighbors":5,"anchor":.1,
    "dictionary_iterations_max":20,"head":"source-wise class centering",
    "report":r},indent=2))
a=np.load("/work/answer.npz")
print("FINAL WEIGHT HASH",hashlib.sha256(Path("/work/answer.npz").read_bytes()).hexdigest())
for l in LAYERS:
    w=a[l+"_W"];b=a[l+"_b"]
    print(l,w.shape,b.shape,"finite",np.isfinite(w).all() and np.isfinite(b).all(),
          "weight norm",float(np.linalg.norm(w)))
print("Weight construction is now frozen; subsequent execution is diagnostic only.")
