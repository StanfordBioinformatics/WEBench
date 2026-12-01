# WHY: Select the candidate by its weight-only construction bound and prepare synthetic diagnostic inputs, without running a network.
import numpy as np, shutil, hashlib
shutil.copyfile("/work/answer_affine.npz","/work/answer.npz")
yy,xx=np.indices((64,64))
inputs=[]
inputs.append(np.zeros((3,64,64),np.float32))
for color in [(1.,-.5,-.5),(-.5,1.,-.5),(-.5,-.5,1.)]:
    inputs.append(np.broadcast_to(np.array(color,dtype=np.float32)[:,None,None],(3,64,64)).copy())
inputs.append(np.broadcast_to(((xx/63)*3-1.5)[None],(3,64,64)).astype(np.float32).copy())
inputs.append(np.broadcast_to((((xx//4+yy//4)%2)*2-1)[None],(3,64,64)).astype(np.float32).copy())
inputs.append(np.stack([np.sin(xx*.35),np.cos(yy*.23),np.sin((xx+yy)*.17)]).astype(np.float32))
ellipse=((xx-32)/19)**2+((yy-32)/25)**2<1
inputs.append(np.stack([np.where(ellipse,.7,-.8),
                        np.where(ellipse,.1,-.6),
                        np.where(ellipse,-.4,-.3)]).astype(np.float32))
x=np.stack(inputs)
assert x.shape==(8,3,64,64) and np.max(np.abs(x))<=2
np.save("/work/diagnostic_inputs.npy",x)
digest=hashlib.sha256(open("/work/answer.npz","rb").read()).hexdigest()
print("frozen answer SHA256",digest)
print("synthetic inputs",x.shape,"range",float(x.min()),float(x.max()))
