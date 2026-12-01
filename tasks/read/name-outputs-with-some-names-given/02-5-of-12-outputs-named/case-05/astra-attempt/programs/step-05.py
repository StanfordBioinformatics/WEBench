# WHY: Anchor contrasts—compare weight directions for known long- and short-coated breeds, without fitting or evaluating the network.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
C=np.array(W["fc2_w"]); C-=C.mean(0)
M={i:np.array(W[f"conv{i}_w"]).sum((2,3)) for i in range(1,7)}
R4=np.eye(96)
for g in range(4): R4[g*24:(g+1)*24,g*24:(g+1)*24]+=M[4][g*24:(g+1)*24]
products=[("output",C)]
P=C@W["fc1_w"]; products.append(("head",P))
for label,B in [("conv6",M[6]),("conv5",M[5]),("residual",R4),("conv3",M[3]),("conv2",M[2])]:
    P=P@B; products.append((label,P))
for label,P in products:
    Z=P/(np.linalg.norm(P,axis=1,keepdims=True)+1e-15)
    # Fixed semantic contrasts: Pomeranian vs Pug; Scottish Terrier vs Miniature Pinscher.
    directions=np.stack([Z[7]-Z[5],Z[11]-Z[10],(Z[7]+Z[8]+Z[11])/3-(Z[5]+Z[10])/2])
    directions/=np.linalg.norm(directions,axis=1,keepdims=True)
    print(label,"columns: Pom-Pug, Scottie-MinPin, long-short")
    print(np.c_[np.arange(12),Z@directions.T])
    print("cat contrasts 0-6,0-9,6-9",np.array([Z[0]-Z[6],Z[0]-Z[9],Z[6]-Z[9]])@directions.T)
    print("white contrast 3-2",(Z[3]-Z[2])@directions.T)
