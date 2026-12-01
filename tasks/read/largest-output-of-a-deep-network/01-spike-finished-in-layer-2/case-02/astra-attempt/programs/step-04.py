# WHY: Apply global ReLU identities to weight coefficients, not to inputs or activations.
import numpy as np, pickle
D=np.load("/work/source_weights.npz")
with open("/work/groups.pkl","rb") as f: G=pickle.load(f)
c=D["W7"][0].copy()
bias=float(D["b7"][0])
needle=None
for k in range(6,0,-1):
    A=D[f"W{k}"]; b=D[f"b{k}"]
    nxt=np.zeros(A.shape[1])
    residual=[]
    for g in G[k]:
        i=g[0][0]
        cp=sum(c[j]*s for j,s in g if s>0)
        cm=sum(c[j]*(-s) for j,s in g if s<0)
        if cp+cm==0:
            nxt+=cp*A[i];bias+=cp*b[i]
        elif len(g)==1 and k>=3 and np.all(A[i]>=0) and b[i]>=0:
            nxt+=cp*A[i];bias+=cp*b[i]
        else:
            residual.append((i,cp,cm))
            if k==2 and i==1 and cm==0:
                needle=(cp,A[i].copy(),float(b[i]))
            else:
                raise RuntimeError(("Unexpected residual",k,i,cp,cm))
    c=nxt
    print("Collapsed layer",k,"residual",residual,"bias",bias,"coefficient range",(c.min(),c.max()))
print("BASE AFFINE:",c.tolist(),bias)
amp,nc,nb=needle
print("NEEDLE multiplier",amp,"preactivation bias",nb)
# Express the needle preactivation as affine(x) + sum_i t_i * |q_i(x)|.
na=np.zeros(12); nconst=nb; abs_A=[];abs_b=[];abs_t=[]
for g in G[1]:
    i=g[0][0]
    cp=sum(nc[j]*s for j,s in g if s>0)
    cm=sum(nc[j]*(-s) for j,s in g if s<0)
    lin=(cp-cm)/2; ab=(cp+cm)/2
    na+=lin*D["W1"][i]; nconst+=lin*D["b1"][i]
    if ab!=0:
        abs_A.append(D["W1"][i]);abs_b.append(D["b1"][i]);abs_t.append(ab)
        print("abs term",i,"coefficient",ab,"row",D["W1"][i].tolist(),"bias",D["b1"][i])
print("Needle affine:",na.tolist(),nconst)
np.savez("/work/reduced.npz",base_a=c,base_b=np.array(bias),amp=np.array(amp),
         needle_a=na,needle_b=np.array(nconst),
         abs_A=np.array(abs_A),abs_b=np.array(abs_b),abs_t=np.array(abs_t))
