# WHY: Format fixed probe inputs and compute additional weight-only affinities; no network evaluation.
import numpy as np
X=np.load('/work/probes/all.npy')
for b in range(40):
    np.save(f'/work/probes/batch_{b:02d}.npy',X[b*16:(b+1)*16].reshape(16,-1))
A=np.asarray(W['fc2_w'])@np.asarray(W['fc1_w'])
A=A-A.mean(0,keepdims=True)
G=A@A.T
for ridge in [.01,.1,.3]:
    P=np.linalg.inv(G+ridge*np.trace(G)/8*np.eye(8))
    C=-P/np.sqrt(np.outer(np.diag(P),np.diag(P)))
    np.fill_diagonal(C,1)
    print("partial affinities, ridge",ridge)
    print(np.round(C,2))
chars=np.array(list(" .:-=+*#%@"))
for j in range(8):
    gray=(X[j]*.25+.5).mean(0).reshape(32,2,32,2).mean((1,3))
    print("Illustration",j)
    for row in gray: print(''.join(chars[np.clip((row*9).astype(int),0,9)]))
