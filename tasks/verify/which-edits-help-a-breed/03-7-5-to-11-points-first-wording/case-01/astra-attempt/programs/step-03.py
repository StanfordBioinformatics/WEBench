# WHY: Compare supplied edit coefficients across hidden units and changed rows; this is weight-only analysis.
import numpy as np
cs=[8,17,3,15,19,14,18,1,16,2]
D=np.stack([W[f"edit{j}_dw"] for j in range(10)])
T=np.stack([D[j,c] for j,c in enumerate(cs)])
rows=[(j,k) for j in range(10) for k in range(20) if k!=cs[j] and np.any(D[j,k])]
R=np.stack([D[j,k] for j,k in rows])
en=np.linalg.norm(D,axis=(0,1))
print("competitor rows",rows)
print("unit  ten target coefficients  | five competitor coefficients")
for k in np.argsort(en):
    print(k,np.array2string(T[:,k],precision=6,floatmode="fixed",max_line_width=200),
          np.array2string(R[:,k],precision=6,floatmode="fixed",max_line_width=150))
print("target mean/median/min-abs-coefficient")
for j in range(10):
    t=T[j]
    ix=np.argsort(abs(t))[:30]
    print(j,"median",np.median(t),"mean smallest 30",t[ix].mean(),"range",t[ix].min(),t[ix].max())
np.savez("/work/edit_analysis.npz",T=T,R=R,en=en,cs=np.array(cs),rows=np.array(rows))
