# WHY: Use weight comparisons and exact box interval bounds to classify removable or mergeable units.
import numpy as np
z=np.load('/work/source_arrays.npz')
M,b,A=[z[k] for k in ['src_W','src_b','src_A']]
lo,hi=z['box_lo'],z['box_hi']
T=np.column_stack([M,b]); s=np.linalg.norm(T,axis=1); U=T/s[:,None]
G=U@U.T
mn=np.maximum(M,0)@lo+np.minimum(M,0)@hi+b
mx=np.maximum(M,0)@hi+np.minimum(M,0)@lo+b
B=A*s
H=B.T@B
an=np.linalg.norm(B,axis=0)
H=H/(an[:,None]*an[None,:])
print("Always active:",np.where(mn>=0)[0].tolist())
print("Always inactive:",np.where(mx<=0)[0].tolist())
print("Near-opposite augmented rows:",[(i,j,round(G[i,j],9),round(H[i,j],7)) for i in range(128) for j in range(i+1,128) if G[i,j]<-.98])
print("Near-same augmented rows:",[(i,j,round(G[i,j],9),round(H[i,j],7)) for i in range(128) for j in range(i+1,128) if G[i,j]>.998])
np.fill_diagonal(G,0)
for i in range(128):
    j=np.argmax(np.abs(G[i]))
    print(f"{i:3d} norm={s[i]:7.3f} bias={b[i]:8.3f} effect={an[i]:7.4f} range=[{mn[i]:9.3f},{mx[i]:9.3f}] nearest={j:3d} cos={G[i,j]: .7f} outcos={H[i,j]: .5f}")
