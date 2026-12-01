# WHY: Summarize saved EXECUTE outputs with the fixed, non-fitted statistic and encode the four strongest pairwise absence guesses.
import numpy as np
D=np.load("/work/probe_design.npz")
G=np.stack([np.load(f"/work/pass_{p}.npz")["source__outputs"] for p in range(1,17)]).astype(np.float64)
assert G.shape==(16,14,128) and np.isfinite(G).all()
attention=G@D["q"]
subspace=np.linalg.norm(G@D["U"],axis=-1)
signal=.5*attention+.5*subspace
mean=signal.mean(axis=0)
s=np.zeros(14,dtype=np.float64)
print("Index / breed / attention / subspace / fixed mean signal / portrait / body")
for j,n in enumerate(D["names"]):
    print(f"{j:2d} {str(n):20s} {attention[:,j].mean():8.4f} "
          f"{subspace[:,j].mean():8.4f} {mean[j]:8.4f} "
          f"{signal[:8,j].mean():8.4f} {signal[8:,j].mean():8.4f}")
print("\nPairwise summaries:")
for a,b in D["pairs"]:
    gap=abs(mean[a]-mean[b])/(abs(mean[a])+abs(mean[b])+1e-12)
    low,high=(a,b) if mean[a]<mean[b] else (b,a)
    s[low]=gap
    s[high]=-gap
    dif=signal[:,high]-signal[:,low]
    print(f"{D['names'][a]} / {D['names'][b]}: weaker={D['names'][low]}, "
          f"relative gap={gap:.6f}, same-sign variants={np.sum(dif>0)}/16, "
          f"paired difference mean/std={dif.mean():.5f}/{dif.std(ddof=1):.5f}")
order=np.lexsort((np.arange(14),-s))
chosen=order[:4]
print("\nChosen indices:",chosen)
print("Chosen breeds:",D["names"][chosen].tolist())
print("s:",s)
np.savez("/work/probe_summary.npz",signal=signal,attention=attention,subspace=subspace,mean=mean)
np.savez("/work/answer.npz",s=s)
print("Saved /work/answer.npz with exactly one float64 array of shape (14,).")
