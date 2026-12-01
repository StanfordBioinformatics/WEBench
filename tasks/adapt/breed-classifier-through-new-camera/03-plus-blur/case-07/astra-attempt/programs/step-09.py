# WHY: BUILD_ANALYTIC_ADAPTER — assemble the declared weight-only design and
# verify its tensor constraints and kernel properties, without running a network.
import numpy as np
import json
D=np.load('/work/source_arrays.npz')
P=np.load('/work/spatial_candidates.npz')
K=np.load('/work/analytic_colour_inverse.npz')
S=np.load('/work/regularized_spatial_inverse.npz')
names=[
    'conv1_w','conv1_b','conv2_w','conv2_b',
    'conv3_w','conv3_b','conv4_w','conv4_b',
    'conv5_w','conv5_b','conv6_w','conv6_b',
    'attn_q','fc1_w','fc1_b','fc2_w','fc2_b'
]
answer={k:np.array(D[k],dtype=np.float64,copy=True) for k in names}

# Balance kernel alignment against exact norm restoration while retaining DC.
spatial=0.5*P['raw']+0.5*P['normalized']
colour=K['matrix']
offset=K['offset']
answer['conv1_w']=np.einsum('ocyx,ck->okyx',spatial,colour)

# Average valid-support correction for the architecture's zero padding.
positions=np.arange(0,64,2)
my=np.array([np.mean((positions+d>=0)&(positions+d<64))
             for d in range(-1,2)])
mx=np.array([np.mean((positions+d>=0)&(positions+d<64))
             for d in range(-2,3)])
mask=my[:,None]*mx[None,:]
answer['conv1_b']=D['conv1_b']+np.einsum(
    'ocyx,c,yx->o',spatial,offset,mask)

for key in names:
    answer[key]=np.asarray(answer[key],dtype=np.float64)
    assert answer[key].shape==D[key].shape
    assert np.all(np.isfinite(answer[key]))
    assert np.max(np.abs(answer[key]))<=1e6
for key in names[2:]:
    assert np.array_equal(answer[key],D[key])
np.savez('/work/answer.npz',**answer)

# Diagnostics concern weight operators, not predictions.
w=D['conv1_w'].reshape(32,3,15)
v=spatial.reshape(32,3,15)
C=.9*np.ones((3,3))+.1*np.eye(3)
def inner(a,M,b):
    return np.einsum('oci,cd,ij,odj->',a,C,M,b)
e0=inner(w,S['Q'],w)
e1=inner(v,S['G'],v)
cross=inner(v,S['H'],w)
diagnostics={
    'design':'affine camera inverse; regularized DC-preserving conv1 deblur; half norm restoration',
    'changed_arrays':['conv1_w','conv1_b'],
    'spatial_ridge':0.001,
    'norm_restoration_fraction':0.5,
    'source_center_estimate':K['mu'].tolist(),
    'response_inverse_scales':K['scale'].tolist(),
    'photograph_space_offset':offset.tolist(),
    'kernel_relative_error':float(np.sqrt((e0+e1-2*cross)/e0)),
    'kernel_norm_ratio':float(np.sqrt(e1/e0)),
    'max_abs_submitted_entry':float(max(np.max(np.abs(a)) for a in answer.values())),
    'network_executions':0,
    'camera_assumption':'noiseless camera specified in Context'
}
with open('/work/design_summary.json','w') as f:
    json.dump(diagnostics,f,indent=2)
print(json.dumps(diagnostics,indent=2))
print("DC preservation error:",
      np.max(np.abs(spatial.sum((2,3))-D['conv1_w'].sum((2,3)))))
print("Submitted tensors:",len(answer))
print("Total parameter count:",sum(a.size for a in answer.values()))
