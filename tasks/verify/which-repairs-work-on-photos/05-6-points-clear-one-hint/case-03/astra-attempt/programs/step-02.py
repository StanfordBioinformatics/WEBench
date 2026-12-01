# WHY: Identify repair families and distinguish row-mean correction from other edits or damage.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
A = [np.column_stack([W[f"fc{l}_w"], W[f"fc{l}_b"]]) for l in (1,2)]
D = [[W[f"cand{j}_U{l}"] @ W[f"cand{j}_V{l}"].T for l in (1,2)] for j in range(10)]
R = [[A[k]+D[j][k] for k in range(2)] for j in range(10)]
for k in range(2):
    a=A[k]; m=a[:,:128].mean(axis=1)
    print("\nLAYER",k+1,"source mean component",np.linalg.norm(m)*np.sqrt(128),
          "centered norm",np.linalg.norm(a[:,:128]-m[:,None]))
    print("j: mean-edit coefficient against source, residual mean-edit norm, repaired centered norm, repaired bias norm; edit singular values")
    for j in range(10):
        d=D[j][k]; r=R[j][k]; dm=d[:,:128].mean(axis=1)
        coef=dm@m/(m@m)
        residual=np.linalg.norm(dm-coef*m)*np.sqrt(128)
        print(j, np.round([coef,residual,np.linalg.norm(r[:,:128]-r[:,:128].mean(axis=1,keepdims=True)),np.linalg.norm(r[:,128])],5),
              np.round(np.linalg.svd(d,compute_uv=False)[:12],5))
    dist=np.array([[np.linalg.norm(D[i][k]-D[j][k]) for j in range(10)] for i in range(10)])
    print("pairwise edit distances\n",np.round(dist,3))
print("\nLayer2 repaired row means:")
print(np.round(np.array([r[1][:,:128].mean(axis=1) for r in R]),5))
print("Layer2 repaired biases:")
print(np.round(np.array([r[1][:,128] for r in R]),5))
np.savez("/work/head_analysis.npz", A1=A[0],A2=A[1],D1=np.array([d[0] for d in D]),D2=np.array([d[1] for d in D]))
