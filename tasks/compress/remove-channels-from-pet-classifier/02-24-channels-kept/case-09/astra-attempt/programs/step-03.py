# WHY: Measure alignment and low-rank structure of weight products, without evaluating any input.
import numpy as np
S=np.load('/work/source_weights.npz')
s=S['bn6_gamma']/np.sqrt(S['bn6_var']+1e-5)
A=(S['conv6_w']*s[:,None,None,None]).reshape(128,-1)
b=(S['conv6_b']-S['bn6_mean'])*s+S['bn6_beta']
F=S['fc1_w']; T=S['fc2_w']
an=np.linalg.norm(A,axis=1)
fn=np.linalg.norm(F,axis=0)
CA=A@A.T/an[:,None]/an[None,:]
CF=F.T@F/fn[:,None]/fn[None,:]
ix=np.triu_indices(128,1)
print("correlation of conv and fc column cosines",np.corrcoef(CA[ix],CF[ix])[0,1])
print("conv cosines",np.percentile(CA[ix],[0,1,5,25,50,75,95,99,100]))
print("fc cosines",np.percentile(CF[ix],[0,1,5,25,50,75,95,99,100]))
print("nearest antipodal cosines",np.percentile(-np.min(CA,axis=1),[0,25,50,75,100]))
for name,M in [('F_A',F@A),('T_F_A',T@F@A),('T_F',T@F)]:
    sv=np.linalg.svd(M,compute_uv=False)
    print(name,"singular values",np.round(sv[:40],4))
    print("energy ranks",[(k,round(np.sum(sv[:k]**2)/np.sum(sv**2),5)) for k in [8,10,12,16,20,24]])
print("fc1 biases",np.percentile(S['fc1_b'],[0,10,25,50,75,90,100]))
print("fc2 biases",np.percentile(S['fc2_b'],[0,10,25,50,75,90,100]))
print("F row sums",np.percentile(F.sum(axis=1),[0,10,25,50,75,90,100]))
print("F row norms",np.percentile(np.linalg.norm(F,axis=1),[0,10,25,50,75,90,100]))
print("norm F@ones vs F",np.linalg.norm(F@np.ones(128)),np.linalg.norm(F))
for k in [12,24,36]:
    U,d,V=np.linalg.svd(A,full_matrices=False)
    residual=A-(U[:,:k]*d[:k])@V[:k]
    print("conv rank",k,"downstream residual",np.linalg.norm(F@residual)/np.linalg.norm(F@A))
# Compare first- and second-order weight contractions for the exact ReLU odd/even decomposition.
G=A@A.T
H=F.T@F
print("odd contraction norm squared",np.sum(H*G))
print("normalized quadratic contraction norm squared",np.sum(H*(G/an[:,None]/an[None,:])**2))
np.savez('/work/analysis_arrays.npz',A=A,b=b,F=F,T=T)
