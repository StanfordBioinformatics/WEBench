# WHY: Apply the requested median-and-largest-gap rule to rowwise weight features, with symmetric scale normalization.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2,R1,R2=[z[k] for k in ["A1","A2","D1","D2","R1","R2"]]
np.set_printoptions(precision=6,suppress=True,linewidth=180)

def balanced_deviation(x):
    x=np.asarray(x).reshape(10,-1)
    med=np.median(x,axis=0)
    return np.linalg.norm(x-med,axis=1)/(np.linalg.norm(x,axis=1)+np.linalg.norm(med)+1e-15)

m1=D1[:,:,:128].mean(2)
m2=D2[:,:,:128].mean(2)
row_norm2=np.linalg.norm(D2[:,:,:128],axis=2)
base=A2[:,:128]-A2[:,:128].mean(1,keepdims=True)
row_identity=[]
for r in R2:
    t=r[:,:128]-r[:,:128].mean(1,keepdims=True)
    cost=((t[:,None,:]-base[None,:,:])**2).sum(2)
    _,assignment=linear_sum_assignment(cost)
    row_identity.append(np.count_nonzero(assignment!=np.arange(12))/12)
row_identity=np.array(row_identity)

components={
    "fc1_mean_vector":balanced_deviation(m1),
    "fc1_mean_size":balanced_deviation(np.linalg.norm(m1,axis=1)),
    "fc2_row_edit_sizes":balanced_deviation(row_norm2),
    "fc2_mean_vector":balanced_deviation(m2),
    "fc2_full_edit":balanced_deviation(D2[:,:,:128]),
    "fc1_bias":balanced_deviation(D1[:,:,128]),
    "fc2_bias":balanced_deviation(D2[:,:,128]),
    "row_identity":row_identity
}
print("Balanced median-deviation components")
for k,v in components.items():
    print(k,v)

configs={
    "rowwise_signed": ["fc1_mean_vector","fc2_row_edit_sizes","fc2_mean_vector","fc1_bias","fc2_bias","row_identity"],
    "rowwise_sizes": ["fc1_mean_size","fc2_row_edit_sizes","fc2_mean_vector","fc1_bias","fc2_bias","row_identity"],
    "full_output_edit": ["fc1_mean_size","fc2_full_edit","fc2_mean_vector","fc1_bias","fc2_bias","row_identity"]
}
saved={}
for name,keys in configs.items():
    score=np.sqrt(np.sum(np.stack([components[k] for k in keys])**2,axis=0))
    order=np.argsort(score)
    gaps=np.diff(score[order])
    cut=3+int(np.argmax(gaps[2:7]))
    accept=np.zeros(10,dtype=np.float64)
    accept[order[:cut]]=1.
    saved[name+"_score"]=score
    saved[name+"_accept"]=accept
    print("\n",name)
    print("scores",score)
    print("ordered candidates",order)
    print("gaps after 3..7",gaps[2:7])
    print("largest-gap split",cut,"accept",accept)

print("\nSource/repaired fc2 row-mean dispersion (common output shift removed)")
print("source",np.std(A2[:,:128].mean(1)))
print("candidates",np.std(R2[:,:,:128].mean(2),axis=1))
print("\nSource fc1 row-mean norm",np.linalg.norm(A1[:,:128].mean(1)))
print("Candidate repaired fc1 row-mean norms",np.linalg.norm(R1[:,:,:128].mean(2),axis=1))
np.savez("/work/median_comparisons.npz",**saved)
