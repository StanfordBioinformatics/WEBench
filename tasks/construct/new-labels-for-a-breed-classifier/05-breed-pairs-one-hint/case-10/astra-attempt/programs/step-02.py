# WHY: Compare breed-pair weight geometry and fixed-fc1 statistics without evaluating any network input.
import numpy as np
v=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
A=np.asarray(W["fc1_w"]); c=np.asarray(W["fc1_b"])
pairs=np.array([[14,16],[1,5],[13,18],[9,19],[8,12],[15,17],[0,3],[10,11],[2,7],[4,6]])
np.set_printoptions(precision=4,suppress=True,linewidth=180)
vc=v-v.mean(0)
print("pair  cosine  centered-cosine  difference-L2  difference-L1  mean-row-L2  max-row-mean  max-row-L2")
for i,(a,z) in enumerate(pairs):
    d=v[a]-v[z]; m=(v[a]+v[z])/2; u=np.maximum(v[a],v[z])
    print(i,(a,z),np.dot(v[a],v[z])/(np.linalg.norm(v[a])*np.linalg.norm(v[z])),
          np.dot(vc[a],vc[z])/(np.linalg.norm(vc[a])*np.linalg.norm(vc[z])),
          np.linalg.norm(d),np.abs(d).sum(),np.linalg.norm(m),u.mean(),np.linalg.norm(u))
print("centered cosine matrix")
print(vc@vc.T/np.outer(np.linalg.norm(vc,axis=1),np.linalg.norm(vc,axis=1)))
print("fc1 row sum",A.sum(1))
print("fc1 row norm",np.linalg.norm(A,axis=1))
print("fc1 row sum vs head column norm correlation",np.corrcoef(A.sum(1),np.linalg.norm(vc,axis=0))[0,1])
print("fc1 bias vs head column norm correlation",np.corrcoef(c,np.linalg.norm(vc,axis=0))[0,1])
print("fc1 row sums vs biases correlation",np.corrcoef(A.sum(1),c)[0,1])
print("head-column centered norms",np.linalg.norm(vc,axis=0))
print("head-column max-minus-mean",v.max(0)-v.mean(0))
print("head-column mean-minus-min",v.mean(0)-v.min(0))
