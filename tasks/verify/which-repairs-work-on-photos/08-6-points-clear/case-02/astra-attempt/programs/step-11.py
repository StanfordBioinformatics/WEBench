# WHY: Measure linear weight-product components along directions derived from the mislabel matrix and candidate weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
z=np.load("/work/head_analysis.npz")
A,B,D1,D2=[z[k] for k in ("A","B","D1","D2")]
q=W["mislabel_matrix"].sum(axis=0)-1
q=q/np.linalg.norm(q)
r=np.linalg.svd(D1[4],full_matrices=False)[2][0]
p=np.linalg.svd(D1[0],full_matrices=False)[2][0]
H1=A+D1[6]/.875
H2=B+D2[6]/.875
print("merge contrast",q)
for j in ["source","checkpoint"]+list(range(10)):
    if j=="source": a,b=A,B
    elif j=="checkpoint": a,b=H1,H2
    else: a,b=A+D1[j],B+D2[j]
    M=b[:,:128]@a
    contrast=q@M
    print(j,"merge-product norm",np.linalg.norm(contrast),
          "components on edit directions",contrast@r,contrast@p,
          "direct B merge norm",np.linalg.norm(q@b[:,:128]),
          "bias contrast",q@b[:,-1])
    print(" centered product direction",np.round((np.eye(12)-np.ones((12,12))/12)@M@r,5))
