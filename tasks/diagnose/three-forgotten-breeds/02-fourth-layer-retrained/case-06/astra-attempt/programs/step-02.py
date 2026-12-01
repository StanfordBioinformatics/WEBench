# WHY: Compute class-to-conv4 weight alignments and conv4 structural statistics without evaluating inputs.
import numpy as np
w = np.load("/work/weights.npz")
names = ["Birman","Boxer","British Shorthair","Chihuahua","English Cocker Spaniel",
         "German Shorthaired Pointer","Keeshond","Leonberger","Miniature Pinscher",
         "Newfoundland","Pomeranian","Pug","Russian Blue","Samoyed","Sphynx","Wheaten Terrier"]
F2 = w["fc2_w"] - w["fc2_w"].mean(axis=0)
F1 = w["fc1_w"]
A5 = w["conv5_w"].sum(axis=(2,3))
A6 = w["conv6_w"].sum(axis=(2,3))
K4 = np.zeros((96,96,3,3))
for g in range(4):
    K4[24*g:24*(g+1),24*g:24*(g+1)] = w["conv4_w"][24*g:24*(g+1)]
A4 = K4.sum(axis=(2,3))
b4 = w["conv4_b"]
P = F2 @ F1 @ A6 @ A5
paths = {
  "signed": P,
  "head+": np.maximum(F2,0) @ F1 @ A6 @ A5,
  "fc1+": F2 @ np.maximum(F1,0) @ A6 @ A5,
  "conv6+": F2 @ F1 @ np.maximum(A6,0) @ A5,
  "positive": np.maximum(F2,0) @ np.maximum(F1,0) @ np.maximum(A6,0) @ np.maximum(A5,0)
}
print("conv4 block summaries: weight norm, bias mean, bias std, DC norm, center norm")
for g in range(4):
    k=w["conv4_w"][g*24:(g+1)*24]; b=b4[g*24:(g+1)*24]
    print(g, np.linalg.norm(k), b.mean(),b.std(),np.linalg.norm(k.sum((2,3))),np.linalg.norm(k[:,:,1,1]))
for key,D in paths.items():
    D=D-D.mean(0)
    D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print("\n",key,": bias, kernel row sums, kernel diagonal, path norm through A4")
    for j in range(16):
        print(j, names[j], np.round([D[j]@b4, D[j]@A4.sum(1),
             D[j]@A4.diagonal(), np.linalg.norm(D[j]@A4)],3))
np.savez("/work/path_analysis.npz",P=P,A4=A4,K4=K4,A5=A5,A6=A6,F1=F1,F2=F2)
