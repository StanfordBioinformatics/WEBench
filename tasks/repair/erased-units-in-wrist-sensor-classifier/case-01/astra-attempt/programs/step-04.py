# WHY: Identify likely unchanged weights and whether PyTorch is available for initialization arithmetic only.
import numpy as np, importlib.util
print("torch available",importlib.util.find_spec("torch") is not None)
np.set_printoptions(precision=7,suppress=True,linewidth=160)
A,B,C,D=[W[k] for k in ["W1","W2","W3","W4"]]
print("W3 exact initialization-grid fractions by column",
      np.mean(C*2**25==np.round(C*2**25),axis=0))
for j in [2,4]:
    print("C",j,"range",C[:,j].min(),C[:,j].max(),"first 32",C[:32,j])
dn=np.linalg.norm(D,axis=0)
bn=np.linalg.norm(B,axis=0)
print("smallest W4 column norms",[(int(i),float(dn[i]),float(W["b3"][i]),float(np.max(abs(D[:,i])))) for i in np.argsort(dn)[:30]])
print("smallest W2 column norms",[(int(i),float(bn[i]),float(W["b1"][i]),float(np.linalg.norm(A[i]))) for i in np.argsort(bn)[:20]])
np.savez("/work/weights_copy.npz",**{k:np.array(v) for k,v in W.items()})
