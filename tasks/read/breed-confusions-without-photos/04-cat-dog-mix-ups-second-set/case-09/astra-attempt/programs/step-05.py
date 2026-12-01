# WHY: Contract reverse weight directions with first-layer filter norms and colour descriptors.
# These are weight statistics, not responses to synthetic images.
import numpy as np, sys
from scipy.ndimage import gaussian_filter
sys.path.insert(0,"/work")
from weight_templates import transpose_conv,ascii_image
np.set_printoptions(precision=4,suppress=True,linewidth=140)
w1=W["conv1_w"]
lum=w1.sum(1)
edge=lum-lum.mean((1,2),keepdims=True)
des=np.column_stack([
    np.linalg.norm(edge.reshape(32,-1),axis=1),
    np.linalg.norm(w1.reshape(32,-1),axis=1),
    w1.sum((2,3)),
    np.linalg.norm(np.diff(lum,axis=2).reshape(32,-1),axis=1),
    np.linalg.norm(np.diff(lum,axis=1).reshape(32,-1),axis=1),
])
results={}
for typ in ["raw","normalized","preconditioned"]:
    V={k:np.array(v) for k,v in W.items()}
    if typ!="raw":
        for k in ["conv2","conv3","conv4","conv5","conv6"]:
            w=V[k+"_w"]; groups=4 if k=="conv4" else 1
            for g in range(groups):
                sl=slice(g*w.shape[0]//groups,(g+1)*w.shape[0]//groups)
                a=w[sl].reshape(w.shape[0]//groups,-1)
                if typ=="normalized":
                    a=a/np.linalg.norm(a,axis=1,keepdims=True)
                else:
                    c=a@a.T
                    a=np.linalg.solve(c+np.trace(c)/len(c)*np.eye(len(c)),a)
                w[sl]=a.reshape(w[sl].shape)
    F=V["fc2_w"]-V["fc2_w"].mean(0)
    d=F@V["fc1_w"]
    z=np.zeros((8,128,8,8)); z[:,:,3:5,3:5]=d[:,:,None,None]/4
    z=transpose_conv(z,V["conv6_w"],(128,8,8),pad=(3,0))
    z=transpose_conv(z,V["conv5_w"],(96,8,8),pad=(0,3))
    z=z+transpose_conv(z,V["conv4_w"],(96,8,8),pad=(1,1),groups=4)
    z=np.repeat(np.repeat(z,2,axis=2),2,axis=3)/4
    z=transpose_conv(z,V["conv3_w"],(64,16,16),pad=(2,2),dilation=2)
    z=transpose_conv(z,V["conv2_w"],(32,32,32),stride=2,pad=(2,1))
    # Spatial descriptor fields formed only by contracting weight-derived tensors.
    maps=np.einsum("nchw,cd->ndhw",z,des)
    maps=(maps+maps[:,:,:,::-1])/2
    results[typ]=maps
    print("\nMETHOD",typ,"columns: gray-edge norm, RGB norm, R/G/B DC, x/y variation")
    aggregate=maps.mean((2,3))
    aggregate/=np.linalg.norm(z.reshape(8,-1),axis=1)[:,None]
    print(aggregate)
    if typ=="preconditioned":
        for u in range(8):
            print("Texture map UNIT",u)
            print(ascii_image(gaussian_filter(maps[u,0],1),24))
np.savez("/work/descriptor_maps.npz",**results)
