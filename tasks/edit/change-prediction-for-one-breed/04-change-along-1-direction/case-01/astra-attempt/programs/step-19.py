# WHY: Construct three prescribed mean-direction edits, with no behavioral optimization or network evaluation.
import numpy as np, json
base=np.load('/work/measured.npz')
p=[np.load('/work/pass_%d.npz'%i) for i in range(4,16)]
G=np.concatenate([base['G'][None],
    np.concatenate([a['source__features'] for a in p]).reshape(5,36,128)],axis=0)
H=np.concatenate([base['H'][None],
    np.concatenate([a['source__hidden'] for a in p]).reshape(5,36,128)],axis=0)
Z=np.concatenate([base['Z'][None],
    np.concatenate([a['source__outputs'] for a in p]).reshape(5,36,4)],axis=0)
np.savez('/work/all_measured.npz',G=G,H=H,Z=Z)
mt=G[:,:4].mean(axis=(0,1))
mr=G[:,4:].mean(axis=(0,1))
energy=np.mean(G**2,axis=(0,1))
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); B=np.asarray(W['fc2_w'])
j=100
I=np.eye(128)
row_energy=np.sum(A*A)/128
metrics={
    'euclidean': I,
    'channel': np.diag(1/(energy+energy.mean())),
    'head': np.linalg.inv(I+(A.T@A)/row_energy)
}
gain=24.0/(B[1,j]-B[3,j])
U=np.zeros((128,1),dtype=np.float64); U[j,0]=1.
meta={}
for name,M in metrics.items():
    t=mt/np.sqrt(mt@M@mt)
    r=mr/np.sqrt(mr@M@mr)
    q=M@(t-r)
    q=q/(q@mt)
    V=np.r_[gain*q-A[j],-b[j]][None].astype(np.float64)
    np.savez('/work/candidate_%s.npz'%name,U=U,V=V)
    meta[name]={'metric_cosine':float(t@M@r),
                'q_norm':float(np.linalg.norm(q)),
                'V_max':float(np.abs(V).max())}
np.savez('/work/concept_summaries.npz',target_mean=mt,reference_mean=mr,
         channel_energy=energy)
with open('/work/design.json','w') as f:
    json.dump({'carrier':j,'gain':gain,'variants':meta},f,indent=2)
print("carrier observed maximum activation",H[:,:,j].max())
print("gain",gain)
print(json.dumps(meta,indent=2))
print("All three candidates are now fixed.")
