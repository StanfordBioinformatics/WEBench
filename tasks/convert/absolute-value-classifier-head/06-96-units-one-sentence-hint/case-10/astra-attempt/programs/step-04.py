# WHY: Detect parallel hidden hyperplanes and algebraic dependencies using weights only.
import numpy as np
z=np.load("/work/source_arrays.npz")
S,b,A=[z[k] for k in ["S","b","A"]]
norm=np.linalg.norm(S,axis=1)
U=S/norm[:,None]; co=U@U.T
np.fill_diagonal(co,0)
print("additional near-parallel directions (incoming cosine > .999)")
for i in range(128):
    for j in range(i):
        if abs(co[i,j])>.999:
            alpha=(S[i]@S[j])/(S[j]@S[j])
            if abs(b[i]-alpha*b[j])>0.02:
                print(j,i,"cos",co[i,j],"scale",alpha,"bias_offset",b[i]-alpha*b[j],
                      "Acos",A[:,i]@A[:,j]/np.linalg.norm(A[:,i])/np.linalg.norm(A[:,j]))
print("closest incoming-direction cosine for special rows")
special=[3,14,16,22,38,42,67,71,74,82,93,98,105,112,120]
for i in special:
    j=np.argmax(abs(co[i]))
    print(i,int(j),co[i,j],b[i],b[j])
print("singular values special incoming rows",np.linalg.svd(S[special],compute_uv=False))
# Near-cancelling output directions may reduce the affine rank.
print("output directional relations among special rows")
An=A/np.linalg.norm(A,axis=0)
for i in special:
    j=np.argmax(np.where(np.arange(128)==i,0,np.abs(An.T@An[:,i])))
    print(i,int(j),An[:,i]@An[:,j])
