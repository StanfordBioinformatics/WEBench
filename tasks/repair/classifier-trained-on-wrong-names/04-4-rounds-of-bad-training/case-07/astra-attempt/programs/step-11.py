# WHY: Validate the repaired parameter geometry against intact class contrasts and the unchanged trunk, without evaluating a network.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=190)
src=np.load("/work/head.npz"); rep=np.load("/work/affine_head.npz")
K=np.load("/work/gram.npz")["K"]
ev,V=np.linalg.eigh(K); top=V[:,-12:]
g=[[0,3,6,7],[1,2,5,11],[10,4,8,9]]
s=np.full(12,-1/9);s[[0,1,10]]=1/3;s/=np.linalg.norm(s)
vectors=[("global retained contrast",s)]
for gg in g:
    x=np.zeros(12);x[gg[0]]=1;x[gg[1:]]=-1/3;x/=np.linalg.norm(x)
    vectors.append(("winner "+str(gg[0]),x))
    for i in range(1,4):
        for j in range(i+1,4):
            x=np.zeros(12);x[gg[i]]=1/np.sqrt(2);x[gg[j]]=-1/np.sqrt(2)
            vectors.append((str(gg[i])+"-"+str(gg[j]),x))
for name,Z in [("source",src),("repaired",rep)]:
    A=Z["A"][:,:128];B=Z["B"][:,:128]
    print("\n",name,"name, B norm, BA centered norm, BA common coefficient, conv6 Rayleigh, top12 fraction")
    for label,x in vectors:
        b=x@B;c=b@A;cc=c-c.mean()
        print(label,np.linalg.norm(b),np.linalg.norm(cc),np.sqrt(128)*c.mean(),
              (cc@K@cc)/(cc@cc),np.sum((cc@top)**2)/(cc@cc))
# Compare remaining broad moment correlations across all output contrasts.
A=rep["A"][:,:128];B=rep["B"][:,:128];m=A.mean(1)
print("\nrepaired class contrast-v-rowmean correlations")
print([np.corrcoef(x@B,m)[0,1] for label,x in vectors])
