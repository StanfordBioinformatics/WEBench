# WHY: Compare algebraic head weight products and row-difference geometry; these are weight-only diagnostics.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
Z=np.load("/work/heads.npz"); A,B,D,E,P,Q=[Z[k] for k in ["A","B","D","E","P","Q"]]
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
def cosine(a,b):
    return np.vdot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b))
print("fc1 edit cosine matrix")
print(np.array([[cosine(x,y) for y in D] for x in D]))
# Class-centering removes the irrelevant common output row.
H=np.eye(12)-np.ones((12,12))/12
products=np.stack([q[:,:128]@p for p,q in zip(P,Q)])
product0=B[:,:128]@A
print("\nClass-centered weight similarities to candidate0, candidate8, source")
for j in range(10):
    print(j, "fc1",cosine(P[j],P[0]),cosine(P[j],P[8]),
          "fc2",cosine(H@Q[j],H@Q[0]),cosine(H@Q[j],H@Q[8]),
          "products",cosine(H@products[j],H@products[0]),cosine(H@products[j],H@products[8]),cosine(H@products[j],H@product0))
print("\nWithin-group weight difference cosines relative to candidate0 and candidate8")
for j in range(10):
    row=[]
    for g in groups:
        C=np.eye(4)-np.ones((4,4))/4
        row.append([cosine(C@Q[j,g], C@Q[0,g]),
                    cosine(C@products[j,g],C@products[0,g]),
                    np.linalg.norm(C@Q[j,g]),
                    np.linalg.norm(C@products[j,g])])
    print(j,np.array(row))
print("\nFc1 per-row sum distribution; bias stats")
for j in range(10):
    print(j,np.quantile(P[j,:,:128].sum(axis=1),[0,.1,.25,.5,.75,.9,1]),np.linalg.norm(P[j,:,-1]))
print("\nRows altered between 0 and 9: fit extra edit against same-row repair")
for i in [4,5,7,8,9]:
    dd=Q[9,i]-Q[0,i]; ee=E[0,i]
    a=dd@ee/(ee@ee)
    print(i,"scalar",a,"residual",np.linalg.norm(dd-a*ee))
# Fits to weight row dictionaries can distinguish simple row mixing from novel directions.
dictmat=np.vstack([B,Q[0]])
T=Q[9]@np.linalg.pinv(dictmat)
print("\nCandidate9 fit in source and candidate0 output-row span residual",np.linalg.norm(Q[9]-T@dictmat))
for i in [4,5,7,8,9]:
    print(i,T[i,:12],T[i,12:])
