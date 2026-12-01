# WHY: Compare correction directions and group-wise strengths using only supplied weight edits.
import numpy as np
z=np.load("/work/head_edits.npz")
A1,A2,D1,D2=(z[k] for k in ["A1","A2","D1","D2"])
np.set_printoptions(precision=5,suppress=True,linewidth=170)
m1=D1[:,:,:128].mean(axis=2)
med=np.median(m1,axis=0)
print("fc1 row-mean steps: overall mean, row std, median, cosine to median step, projection onto median step")
for j in range(10):
    cos=np.dot(m1[j],med)/(np.linalg.norm(m1[j])*np.linalg.norm(med))
    proj=np.dot(m1[j],med)/np.dot(med,med)
    print(j, m1[j].mean(),m1[j].std(),np.median(m1[j]),cos,proj,
          "final fc1 weight mean",(A1[:,:128]+D1[j,:,:128]).mean())
print("Median step overall mean, norm:",med.mean(),np.linalg.norm(med))
print("\nfc1 bias steps: mean, norm, cosine to median")
b=D1[:,:,128]; medb=np.median(b,axis=0)
for j in range(10):
    cos=np.dot(b[j],medb)/max(np.linalg.norm(b[j])*np.linalg.norm(medb),1e-15)
    print(j,b[j].mean(),np.linalg.norm(b[j]),cos)
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
print("\nfc2 group edit norms [bulldogs, cats, small dogs]:")
for j in range(10):
    print(j,[float(np.linalg.norm(D2[j,g,:128])) for g in groups])
print("\nfc2 bias signed deviations from median:")
b2=D2[:,:,128]; medb2=np.median(b2,axis=0)
print(b2-medb2)
