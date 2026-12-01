# WHY: Construct ridge-whitened reverse projections from weight Gram matrices, not input/output examples.
import numpy as np
A=np.load("/work/weights_copy.npz")
# Save reusable adjoint code; its inputs are weight-derived coefficient tensors.
code=r'''
import numpy as np
def adjoint(v,k,shape,stride=1,pad=(0,0),dilation=1,groups=1):
    N,OC,H,W=v.shape
    IC,IH,IW=shape
    kh,kw=k.shape[-2:]
    z=np.zeros((N,IC,IH,IW))
    og=OC//groups; ig=IC//groups
    for y in range(kh):
      yi=np.arange(H)*stride-pad[0]+y*dilation
      vy=np.where((yi>=0)&(yi<IH))[0]
      for x in range(kw):
        xi=np.arange(W)*stride-pad[1]+x*dilation
        vx=np.where((xi>=0)&(xi<IW))[0]
        if not len(vy) or not len(vx): continue
        for g in range(groups):
          vs=v[:,g*og:(g+1)*og][:,:,vy][:,:,:,vx]
          out=np.einsum("nohw,oi->nihw",vs,k[g*og:(g+1)*og,:,y,x],optimize=True)
          for jj,j in enumerate(vy):
            z[:,g*ig:(g+1)*ig,yi[j],xi[vx]]+=out[:,:,jj]
    return z
def whiten(k,ridge):
    flat=k.reshape(k.shape[0],-1)
    G=flat@flat.T
    reg=ridge*np.trace(G)/len(G)
    return np.linalg.solve(G+reg*np.eye(len(G)),flat).reshape(k.shape)
'''
open("/work/weight_algebra.py","w").write(code)
exec(code)
F=A["fc2_w"]-A["fc2_w"].mean(axis=0,keepdims=True)
B=np.zeros((96,96,3,3))
for g in range(4):
    B[g*24:(g+1)*24,g*24:(g+1)*24]=A["conv4_w"][g*24:(g+1)*24]
B[np.arange(96),np.arange(96),1,1]+=1
results={}
for ridge in [0.03,0.3,3.0]:
    Ks={n:whiten(A[f"conv{n}_w"],ridge) for n in [1,2,3,5,6]}
    Ks[4]=whiten(B,ridge)
    H=whiten(A["fc1_w"],ridge)
    for mode in ["positive","center"]:
        def gate(v):
            if mode=="center": v=v-v.mean(axis=0,keepdims=True)
            return np.maximum(v,0)
        v=gate(gate(F)@H)[:,:,None,None]*np.ones((1,1,8,8))/64
        v=gate(adjoint(v,Ks[6],(128,8,8),pad=(3,0)))
        v=gate(adjoint(v,Ks[5],(96,8,8),pad=(0,3)))
        v=gate(adjoint(v,Ks[4],(96,8,8),pad=(1,1)))
        v=np.repeat(np.repeat(v,2,axis=2),2,axis=3)/4
        v=gate(adjoint(v,Ks[3],(64,16,16),pad=(2,2),dilation=2))
        v=gate(adjoint(v,Ks[2],(32,32,32),stride=2,pad=(2,1)))
        z=adjoint(v,Ks[1],(3,64,64),stride=2,pad=(1,2))
        results[f"{ridge}_{mode}"]=z
np.savez("/work/whitened_weight_projections.npz",**results)
np.set_printoptions(precision=3,suppress=True,linewidth=160)
for name,z in results.items():
    rgb=z.mean(axis=(2,3))
    rgb=rgb/(z.std(axis=(1,2,3))[:,None]+1e-20)
    print(name,"RGB means/std:\n",rgb)
    coarse=z.reshape(12,3,8,8,8,8).mean(axis=(3,5))
    print("Coarse RMS:",np.round(coarse.std(axis=(1,2,3))/z.std(axis=(1,2,3)),3))
print("FC2 row norms:",np.round(np.linalg.norm(F,axis=1),3))
