# WHY: Measure cancellation and alignment between weight tensors, not network behavior.
import numpy as np
S=np.asarray(W["src_W"]); b=np.asarray(W["src_b"]); A=np.asarray(W["src_A"])
T=np.column_stack([S,b])
M=np.load("/work/moments.npz"); lab=M["groups"]
for g in range(lab.max()+1):
    ix=np.where(lab==g)[0]
    if len(ix)==1: continue
    i,j=ix
    r=float(T[j]@T[i]/(T[i]@T[i]))
    comb=A[:,i]+abs(r)*A[:,j]
    cs=float(A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
    rel=np.linalg.norm(comb)/(np.linalg.norm(A[:,i])+abs(r)*np.linalg.norm(A[:,j]))
    resid=T[j]-r*T[i]
    print(f"{i:3d},{j:3d} ratio={r: .5f} A-cos={cs: .7f} cancellation-ratio={rel:.7f} "
          f"combined-A={np.linalg.norm(comb):.7f} affine-residual={np.linalg.norm(resid):.7f}")
