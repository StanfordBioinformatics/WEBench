# WHY: Detect exact initialization-grid coordinates and compare longer corner fingerprints using weights only.
import numpy as np, time
D=np.load("/work/source.npz"); A=D["W1"]; V=D["W3"]; B=D["W2"]
np.set_printoptions(precision=8,suppress=True,linewidth=180)
grid=np.abs(V*2**26-np.round(V*2**26))
print("W3 columns: absmax, fraction exactly on initializer grid, fraction within initializer range")
print(np.column_stack([np.arange(64),abs(V).max(axis=0),(grid==0).mean(axis=0),(abs(V)<=.125).mean(axis=0)]))
print("columns 0,18,30,58:")
print(V[:,[0,18,30,58]])
# Candidate seeds from the short scan: assess a set of distinct corner coordinates.
seeds=np.load("/work/seed_scan.npz")["seeds"]
indices=np.array([0,1,2,25,26,27,28,55,756,757,782,783])
ranks=[]
for seed in seeds:
    raw=np.random.RandomState(int(seed)).randint(0,2**32,size=10902,dtype=np.uint32)
    U=(raw&np.uint32(0xffffff)).astype(np.float32)/np.float32(2**24)
    ini=(U[:9408]*np.float32(2/28)-np.float32(1/28)).reshape(12,784)
    ib=U[9408:9420]*np.float32(2/28)-np.float32(1/28)
    diff=A[:,indices]-ini[:,indices]
    ranks.append((np.mean(np.sort(np.std(diff,axis=1))[:9]),int(seed),np.std(diff,axis=1),D["b1"]-ib+diff.mean(axis=1)))
for r in sorted(ranks,key=lambda x:x[0])[:6]: print("seed corner residual",r)
