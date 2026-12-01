# WHY: Examine quantization and norm patterns in stored weights for untouched initialization values.
import numpy as np
w=np.load("/work/source_weights.npz")
A,B,C,D=[w[k] for k in ("W1","W2","W3","W4")]
a,b,c,d=[w[k] for k in ("b1","b2","b3","b4")]
np.set_printoptions(precision=8,suppress=True)
q=C*2**25
print("W3 initial-grid fraction by column",np.mean(q==np.round(q),axis=0))
print("W3 within init bounds",np.mean(np.abs(C)<=.25,axis=0))
print("W3 column13 first40",C[:40,13])
print("W3 column4 first20",C[:20,4])
print("W3 column7 first20",C[:20,7])
# A genuinely unmodified W1 row should match the default float32 uniform grid.
bound=np.float32(1/np.sqrt(96))
u=(A.astype(np.float64)+float(bound))/(2*float(bound))*2**24
r=np.round(u)
recon=(r.astype(np.float32)/np.float32(2**24)*np.float32(2*bound)-bound).astype(float)
fraction=np.mean(recon==A,axis=1)
best=np.argsort(-fraction)[:20]
print("potential unchanged W1 rows",[(int(i),float(fraction[i]),float(np.linalg.norm(A[i])),float(a[i])) for i in best])
print("W1 selected row",int(best[0]),A[best[0],:12])
print("W3 selected cols squared norms",np.sum(C[:,[4,7,13]]**2,axis=0))
