# WHY: Independent validation: compute E_j, F_j of the candidate vs sources on the fresh
# sequences, plus a per-sequence breakdown to check worst-case behavior and interval estimate.
import numpy as np
d3=np.load("/work/pass_3.npz")
YA=d3["A__outputs"]; YB=d3["B__outputs"]; Ym=d3["answer__outputs"]
import numpy as np
def metrics(Ysrc, Yhat, sl):
    Ys=Ysrc[:,sl,:]; Yh=Yhat[:,sl,:]
    ybar=Ys.reshape(-1,4).mean(0)
    num=np.sum((Yh-Ys)**2); den=np.sum((Ys-ybar)**2)
    return num, den
for j,(Ysrc,nm) in enumerate([(YA,"A"),(YB,"B")]):
    Yhat=Ym[:,:,4*j:4*j+4]
    num,den=metrics(Ysrc,Yhat,slice(0,256))
    E=np.sqrt(num/den)
    num4,den4=metrics(Ysrc,Yhat,slice(192,256))
    F=np.sqrt(num4/den4)
    print(f"{nm}: E = {E:.4e}  F = {F:.4e}")
    # per-sequence
    Es=[]
    for i in range(5):
        Ys=Ysrc[i]; Yh=Yhat[i]
        e=np.sqrt(np.sum((Yh-Ys)**2)/np.sum((Ys-Ys.mean(0))**2))
        Es.append(e)
    print("   per-seq E:", np.round(Es,5))
