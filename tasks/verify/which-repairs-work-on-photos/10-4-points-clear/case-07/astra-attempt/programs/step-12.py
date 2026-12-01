# WHY: Decode the quantized reference head and compare candidates to it using weight-only metrics.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
ar=A+D[4][0]/1.55
br=B+D[4][1]/1.55
print("decoded norms",np.linalg.norm(ar),np.linalg.norm(br))
print("decoded B rowmeans",br[:,:-1].mean(1))
print("decoded B biases",br[:,-1])
print("fc2 decoded values exact float32 max error",np.max(np.abs(br-br.astype(np.float32))))
def gram(a,c):
    r=np.linalg.norm(a,axis=1); s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
groups=[[0,1,3,4],[2,7,8,10],[5,6,9,11]]
P=np.eye(12)-np.ones((12,12))/12
k22=gram(ar,ar)
for j in [-1]+list(range(10)):
    a,b=(A,B) if j==-1 else (A+D[j][0],B+D[j][1])
    k11=gram(a,a); k12=gram(a,ar)
    out=[]
    for ids in [list(range(12))]+groups:
        p=np.eye(len(ids))-np.ones((len(ids),len(ids)))/len(ids)
        x=p@b[ids,:-1]; y=p@br[ids,:-1]
        xx=np.trace(x@k11@x.T); yy=np.trace(y@k22@y.T); xy=np.trace(x@k12@y.T)
        out.append((xy/np.sqrt(xx*yy),np.sqrt(xx/yy)))
    print(j,"global and group angular cosines/norm ratios",np.array(out),
          "\nweight distances A,B",np.linalg.norm(a-ar),np.linalg.norm(P@(b-br)))
np.savez('/work/decoded_reference.npz', A=ar, B=br)
