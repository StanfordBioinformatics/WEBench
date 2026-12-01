# WHY: Directly summarize saved outputs and prepare background-only controls.
import numpy as np
from scipy.special import softmax
from pathlib import Path
np.set_printoptions(precision=3,suppress=True,linewidth=150)
L=np.load("/work/logits_original.npy")
C=np.concatenate([np.load(f"/work/pass_{i}.npz")["source__outputs"].reshape(-1,8)
                  for i in range(41,49)]).reshape(16,8,8)
np.save("/work/logits_crossed.npy",C)
M=np.load("/work/law_mappings.npy")
print("Crossed-set mean probabilities:\n",softmax(C,axis=-1).mean(0))
for name,Z in [("original",L),("crossed",C),("combined",np.concatenate([L,C]))]:
    P=softmax(Z,axis=-1).mean(0)
    for criterion,A in [("mean probability",np.log(np.maximum(P,1e-12))),
                        ("mean logit",Z.mean(0))]:
        scores=A[np.arange(8)[None,:],M].sum(1)
        print(name,criterion)
        for k in np.argsort(scores)[-4:][::-1]:
            print(M[k],round(float(scores[k]),4))
# Remove only the animal-rendering section from the fixed renderer.
src=Path("/work/render.py").read_text()
a=src.index("    depth=np.full")
b=src.index("    # Camera-like")
background_src=src[:a]+src[b:]
ns={}
exec(compile(background_src,"background_only","exec"),ns)
B=np.stack([ns["render"](0,n).astype(np.float32) for n in range(16)])
np.save("/work/background_controls.npy",B)
print("Background-only control shape:",B.shape)
