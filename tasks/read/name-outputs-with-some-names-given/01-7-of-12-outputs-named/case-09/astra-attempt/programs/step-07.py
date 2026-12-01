# WHY: Project weight-row embeddings onto contrasts formed solely from named anchor weights.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=160)
F=np.asarray(W["fc2_w"])
B=np.asarray(W["fc1_w"])
C6=np.asarray(W["conv6_w"])
C5=np.asarray(W["conv5_w"])
embeddings={
    "output rows":F,
    "head product":F@B,
    "head+conv6 kernels":(F@B)@C6.reshape(128,-1),
    "head+conv6+conv5 channel sums":F@B@C6.sum((2,3))@C5.sum((2,3)),
}
# Anchor-only contrast coefficients. These define directions in weight space, not data targets.
contrasts=np.zeros((3,12))
contrasts[0,[3,9,4,10]]=0.25
contrasts[0,[1,2]]=-0.5
contrasts[1,[3,9]]=0.5
contrasts[1,[4,10]]=-0.5
contrasts[2,2]=1
contrasts[2,1]=-1
for name,X in embeddings.items():
    X=X-X.mean(0)
    X=X/np.linalg.norm(X,axis=1,keepdims=True)
    axes=contrasts@X
    axes/=np.linalg.norm(axes,axis=1,keepdims=True)
    print("\n",name)
    print("columns: long/short anchor contrast, dark/light contrast, Shiba/Pointer contrast")
    print(X@axes.T)
    print("unit5 minus unit7",(X[5]-X[7])@axes.T)
    print("unit5 minus unit8",(X[5]-X[8])@axes.T)
    print("axis Gram\n",axes@axes.T)
    # Coordinates accounting for overlap between these three weight directions.
    print("coordinates in joint contrast basis\n",X@np.linalg.pinv(axes))
