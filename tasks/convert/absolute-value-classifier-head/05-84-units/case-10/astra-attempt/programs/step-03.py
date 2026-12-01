# WHY: Examine exact weight-level cancellation, output alignment, and affine rank in paired units.
import numpy as np
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
T=np.column_stack((S,b)); n=np.linalg.norm(T,axis=1); U=T/n[:,None]
B=A*n[None,:]; sim=U@U.T
pairs=[]
for i in range(128):
    for j in range(i+1,128):
        if abs(sim[i,j])>.999:
            pairs.append((i,j,1 if sim[i,j]>0 else -1))
print("i j orientation   output-cos  |B_i+B_j|  |B_i-B_j|  ||difference rows||")
for i,j,s in pairs:
    cos=B[:,i]@B[:,j]/(np.linalg.norm(B[:,i])*np.linalg.norm(B[:,j]))
    print(f"{i:3d} {j:3d} {s:2d} {cos: .8f} {np.linalg.norm(B[:,i]+B[:,j]):10.6f} {np.linalg.norm(B[:,i]-B[:,j]):10.6f} {np.linalg.norm(U[i]-s*U[j]):10.6f}")
print("paired sum norms sorted:")
print(sorted((float(np.linalg.norm(B[:,i]+B[:,j])),i,j,s) for i,j,s in pairs))
np.savez("/work/pairs.npz",pairs=np.array(pairs,dtype=np.int64))
