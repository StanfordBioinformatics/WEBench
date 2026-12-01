# WHY: Compare output-associated filter tensors without images, activations, or behavioral fitting.
import numpy as np
from scipy.spatial.distance import cdist
W=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
F=W["fc2_w"]
A=W["fc1_w"]
unknown=[2,4,6,10,11]
anchors=[0,1,3,5,7,8,9]
print("Anchor columns:",anchors, "(Pom, Havanese, Scottish, Setter, Wheaten, Bulldog, Newfoundland)")
def report(name,X):
    X=X.reshape(12,-1)
    C=1-cdist(X,X,"cosine")
    print("\n"+name)
    print(C[np.ix_(unknown,anchors)])
    print("Unknown pair similarities:\n",C[np.ix_(unknown,unknown)])
P=F@A
K6=np.einsum("uo,ocxy->ucxy",P,W["conv6_w"])
report("Head composed with full conv6 filters",K6)
K65=np.einsum("uoy,ocx->ucyx",K6[:,:,:,0],W["conv5_w"][:,:,0,:])
report("Head composed with full conv6 and conv5 filters",K65)
for p in [0.5,1,2]:
    # Scale fc1 coordinates by row norm only, a weight-derived metric.
    N=np.linalg.norm(A,axis=1)
    report("fc2 with fc1 row-norm power "+str(p),F*N[None,:]**p)
for name,B in [("positive fc1",np.maximum(A,0)),
               ("negative fc1",np.minimum(A,0))]:
    report("fc2 @ "+name,F@B)
np.savez("/work/weight_directions.npz",head=P,k6=K6,k65=K65)
