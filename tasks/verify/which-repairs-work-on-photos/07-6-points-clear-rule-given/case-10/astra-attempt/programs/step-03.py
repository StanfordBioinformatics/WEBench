# WHY: Build median-relative, weight-only deviation scores using the row effects specified in the task.
import numpy as np
from scipy.optimize import linear_sum_assignment
z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2,R1,R2=[z[k] for k in ["A1","A2","D1","D2","R1","R2"]]
np.set_printoptions(precision=5,suppress=True,linewidth=180)

m1=D1[:,:,:128].mean(2)
m2=D2[:,:,:128].mean(2)
s1=np.linalg.norm(m1,axis=1)
b1=np.linalg.norm(D1[:,:,128],axis=1)
b2=np.linalg.norm(D2[:,:,128],axis=1)
w2=np.linalg.norm(D2[:,:,:128],axis=(1,2))
features=np.column_stack([s1,w2,b1,b2])
med=np.median(features,axis=0)
print("Scalar features: fc1 rowmean norm, fc2 edit norm, fc1 bias norm, fc2 bias norm")
print(features)
print("Median",med)
print("Relative scalar deviations\n",np.abs(features/med-1))

def relative_vector_dist(x):
    median=np.median(x,axis=0)
    return np.linalg.norm((x-median).reshape(10,-1),axis=1)/max(np.linalg.norm(median),1e-12)

row_moves=[]
b=A2[:,:128]-A2[:,:128].mean(1,keepdims=True)
for r in R2:
    t=r[:,:128]-r[:,:128].mean(1,keepdims=True)
    c=((t[:,None,:]-b[None,:,:])**2).sum(2)
    _,cols=linear_sum_assignment(c)
    row_moves.append(np.count_nonzero(cols!=np.arange(12))/12)
row_moves=np.array(row_moves)

parts={
    "fc1_mean_magnitude":np.abs(s1/np.median(s1)-1),
    "fc1_mean_vector":relative_vector_dist(m1),
    "fc2_mean_vector":relative_vector_dist(m2),
    "fc2_full_vector":relative_vector_dist(D2[:,:,:128]),
    "fc1_bias_magnitude":np.abs(b1/np.median(b1)-1),
    "fc1_bias_vector":relative_vector_dist(D1[:,:,128]),
    "fc2_bias_magnitude":np.abs(b2/np.median(b2)-1),
    "fc2_bias_vector":relative_vector_dist(D2[:,:,128]),
    "row_identity":row_moves
}
print("\nDeviation components")
for k,v in parts.items():
    print(k,v)

groups=[[0,5,7,10],[1,2,6,11],[3,4,8,9]]
print("\nPer-group norms of fc2 rowmean step")
group_norms=np.stack([np.linalg.norm(m2[:,g],axis=1) for g in groups],axis=1)
print(group_norms)
print("Relative to medians\n",group_norms/np.median(group_norms,axis=0))

configs={
    "rowmeans_bias_magnitudes":["fc1_mean_magnitude","fc2_mean_vector","fc1_bias_magnitude","fc2_bias_magnitude","row_identity"],
    "rowmeans_bias_vectors":["fc1_mean_magnitude","fc2_mean_vector","fc1_bias_vector","fc2_bias_vector","row_identity"],
    "all_rowmean_vectors":["fc1_mean_vector","fc2_mean_vector","fc1_bias_vector","fc2_bias_vector","row_identity"],
    "means_plus_full_fc2":["fc1_mean_magnitude","fc2_mean_vector","fc2_full_vector","fc1_bias_magnitude","fc2_bias_magnitude","row_identity"]
}
for name,keys in configs.items():
    score=np.sqrt(np.sum(np.stack([parts[k] for k in keys])**2,axis=0))
    order=np.argsort(score)
    gaps=np.diff(score[order])
    k=3+np.argmax(gaps[2:7])
    print("\n",name)
    print("scores",score,"order",order)
    print("gaps after 3..7",gaps[2:7],"accept",sorted(order[:k].tolist()))
