# WHY: Evaluate candidate v1 against source outputs on the 7 diagnostic sequences (my own
# measurement of my already-built candidate), computing the task's E_j and F_j metrics.
import numpy as np
d1=np.load("/work/pass_1.npz"); d2=np.load("/work/pass_2.npz")
YA=d1["A__outputs"]; YB=d1["B__outputs"]; Ym=d2["answer__outputs"]
for j,(Ysrc,nm) in enumerate([(YA,"A"),(YB,"B")]):
    Yhat=Ym[:,:,4*j:4*j+4]
    ybar=Ysrc.reshape(-1,4).mean(0)
    num=np.linalg.norm(Yhat-Ysrc)**2
    den=np.linalg.norm(Ysrc-ybar)**2
    E=np.sqrt(num/den)
    Ys4=Ysrc[:,192:,:]; Yh4=Yhat[:,192:,:]; yb4=Ys4.reshape(-1,4).mean(0)
    F=np.sqrt(np.linalg.norm(Yh4-Ys4)**2/np.linalg.norm(Ys4-yb4)**2)
    print(f"{nm}: E = {E:.4e}   F = {F:.4e}   (num {num:.3e} den {den:.3e})")
    # per-output
    for o in range(4):
        print(f"   out {o}: E={np.sqrt(np.linalg.norm(Yhat[:,:,o]-Ysrc[:,:,o])**2/np.linalg.norm(Ysrc[:,:,o]-Ysrc[:,:,o].mean())**2):.3e}")
