# WHY: Recover possible stored-head interpolation scales from weight quantization alone.
import numpy as np
np.set_printoptions(precision=9,suppress=True,linewidth=150)
F=np.load("/work/heads.npz"); B=F["B"]
def err(x):
    xf=x.astype(np.float32)
    sp=np.maximum(np.abs(np.spacing(xf).astype(float)),1e-16)
    z=np.abs(x-xf.astype(float))/sp
    return np.mean(z),np.median(z),np.quantile(z,.95),np.mean(z<1e-5)
for j in [1,4,7]:
    D=F[f"D{j}_2"]
    vals=[]
    for alpha in np.arange(1,4001)/1000:
        vals.append((err(B+D/alpha)[0],float(alpha)))
    vals.sort()
    print("candidate",j,"best",vals[:12])
    for _,alpha in vals[:3]:
        print(alpha,err(B+D/alpha),"absolute residual",np.linalg.norm(B+D/alpha-(B+D/alpha).astype(np.float32)))
    for alpha in [.3125,.625,1.25,.355,.71,1.42,1.09,.545,.2725]:
        print(j,alpha,err(B+D/alpha))
# Also evaluate binary fractions not present in the decimal grid.
for j in [1,4]:
    D=F[f"D{j}_2"]
    vals=sorted((err(B+D/(n/256))[0],n/256) for n in range(1,1025))
    print("binary-scale best",j,vals[:10])
