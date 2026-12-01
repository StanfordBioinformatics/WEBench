# WHY: Test the residual three-row deletion effect symbolically over full activation polytopes.
import sys,numpy as np
from scipy.optimize import linprog
sys.path.insert(0,"/work")
import region_analysis as ra
d=ra.D;i,k=532,993
certified=False
for n in range(5):
    reg={key:v for key,v in np.load(f"/work/region_{n}.npz").items()}
    if not reg["mask"][i]:continue
    G=reg["GI"]/2.**(ra.pa+ra.pc)
    deletion=(d["W2"][:,i,None]*ra.A1[i]+d["W2"][:,k,None]*ra.A1[k])
    rows=np.flatnonzero(np.any(deletion!=0,axis=1))
    difference=np.zeros(13);stable=True
    print("region",n,"affected rows",rows.tolist())
    for j in rows:
        ext=[]
        for g in [G[j],G[j]-deletion[j]]:
            mn=linprog(g[:12],A_ub=reg["A"],b_ub=reg["b"],
                       bounds=list(zip(d["lo"],d["hi"])),method="highs")
            mx=linprog(-g[:12],A_ub=reg["A"],b_ub=reg["b"],
                       bounds=list(zip(d["lo"],d["hi"])),method="highs")
            ext.append((g[12]+mn.fun,g[12]-mx.fun))
        print(int(j),"original/deleted ranges",ext)
        if ext[0][0]>0 and ext[1][0]>0:
            difference-=d["W3"][0,j]*deletion[j]
        elif ext[0][1]<0 and ext[1][1]<0:
            pass
        else:
            stable=False
    if stable and np.any(difference!=0):
        print("nonzero exact affine output-difference coefficients",difference.tolist())
        state=ra.load_status()
        state["pairs"][i,k]=state["pairs"][k,i]=False
        np.savez("/work/proof_status.npz",**state)
        np.savez("/work/pair_532_993_certificate.npz",region=n,coefficients=difference)
        certified=True
        break
print("pair certified non-silent",certified)
