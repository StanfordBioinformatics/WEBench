# WHY: Preserve global RGB weight moments, allocate the fixed head budget, and write the submission without behavioral feedback.
import numpy as np, json
S=np.load("/work/source_weights.npz")
F=np.load("/work/four_blocks.npz")
D=np.load("/work/head_operators.npz")
Lin=np.load("/work/linear_head.npz")
B=np.load("/work/bias_coordinates.npz")
V=D["V"]; A=S["fc1_w"]; ap=F["ap"]
def tap_average(w,input_size,out_size,stride,pad,dilation=1,prior=None):
    if prior is None: prior=np.full(out_size,1/out_size)
    wy=[]; wx=[]
    for k in range(w.shape[2]):
        valid=((np.arange(out_size)*stride-pad[0]+k*dilation)>=0)&((np.arange(out_size)*stride-pad[0]+k*dilation)<input_size)
        wy.append(np.sum(prior[valid]))
    for k in range(w.shape[3]):
        valid=((np.arange(out_size)*stride-pad[1]+k*dilation)>=0)&((np.arange(out_size)*stride-pad[1]+k*dilation)<input_size)
        wx.append(np.sum(prior[valid]))
    return np.einsum("oiyx,y,x->oi",w,np.array(wy),np.array(wx))
T1=tap_average(S["conv1_w"]*F["slope"][None,:,None,None],64,32,2,(1,2))
T2=tap_average(S["conv2_w"],32,16,2,(2,1))
T3=tap_average(S["conv3_w"],16,16,1,(2,2),dilation=2)
W4=np.zeros((96,96,3,3))
for group in range(4):
    W4[group*24:(group+1)*24,group*24:(group+1)*24]=S["conv4_w"][group*24:(group+1)*24]
T4=np.eye(96)+tap_average(W4,8,8,1,(1,1),prior=ap)
T5=tap_average(S["conv5_w"],8,8,1,(0,3),prior=ap)
T6=tap_average(S["conv6_w"],8,8,1,(3,0),prior=ap)
teacher_dc=(V@A@T6@T5@(.8413447460685429*T4)@T3@T2@T1)/64
C1=tap_average(F["c1_w"],64,32,2,(1,1))
C2=tap_average(F["c2_w"],32,16,2,(1,1))
C3=tap_average(F["c3_w"],16,8,2,(1,1),prior=ap)
C4=F["c4_w"][:,:,0,0]
student_dc=C4@C3@C2@C1/16
L=Lin["L"].copy()
Lsum=L.reshape(10,16,64).sum(2)
error=teacher_dc-Lsum@student_dc
spatial=(ap[:,None]*ap[None,:]).reshape(-1)
gram=student_dc.T@student_dc
lam=.01*np.trace(gram)/3+1e-12
for _ in range(60):
    deltaQ=error@np.linalg.solve(gram+lam*np.eye(3),student_dc.T)
    delta=(deltaQ[:,:,None]*spatial[None,None,:]).reshape(10,1024)
    if np.linalg.norm(delta)<=.30*np.linalg.norm(L):break
    lam*=1.5
Lc=L+delta
before=np.linalg.norm(error)/max(np.linalg.norm(teacher_dc),1e-30)
after=np.linalg.norm(teacher_dc-Lc.reshape(10,16,64).sum(2)@student_dc)/max(np.linalg.norm(teacher_dc),1e-30)
print("DC weight-path relative discrepancy, before/after:",before,after)
print("Relative head correction norm:",np.linalg.norm(delta)/np.linalg.norm(L))
metric_chol=D["metric_chol"]
LM=(.6*(Lc.reshape(10,16,64)@metric_chol)).reshape(10,1024)
U,s,vt=np.linalg.svd(LM,full_matrices=False)
records=json.load(open("/work/head_bounds.json"))
bounds={(r["family"],r["k"]):r["bound"] for r in records}
choices=[]
for r in range(1,10):
    for h in range(4,19):
        a=24-r-h
        if ("inner",a) in bounds:
            score=bounds[("outer_abs",h)]+bounds[("inner",a)]+s[r]
            choices.append((score,r,h,a))
choices.sort()
print("Best weight-bound allocations (bound, linear pairs, outer abs pairs, inner abs pairs):",choices[:5])
score,r,h,a=choices[0]
outer=np.load(f"/work/head_factors/outer_abs_{h}.npz")
inner=np.load(f"/work/head_factors/inner_{a}.npz")
f1w=[]; f1b=[]; f2cols=[]
m=D["m"]
Rlin=U[:,:r].T@Lc
for i in range(r):
    rr=Rlin[i]
    f1w.extend([rr,-rr]); f1b.extend([-rr@m,rr@m])
    f2cols.extend([U[:,i],-U[:,i]])
for family in [outer,inner]:
    for i in range(len(family["R"])):
        rr=family["R"][i]
        f1w.extend([rr[:-1],-rr[:-1]]); f1b.extend([rr[-1],-rr[-1]])
        f2cols.extend([family["out"][:,i],family["out"][:,i]])
assert len(f1w)==48
base_bias=.25*V@A@D["bz"]+.5*V@S["fc1_b"]+.5*V@A@D["j"]+D["bv"]
f2b=base_bias+L@m
net={k:np.array(F[k],dtype=np.float64) for k in [
    "c1_w","c1_b","c2_w","c2_b","c3_w","c3_b","c4_w","c4_b"]}
net.update(f1_w=np.array(f1w,dtype=np.float64),f1_b=np.array(f1b,dtype=np.float64),
           f2_w=np.stack(f2cols,axis=1).astype(np.float64),f2_b=np.asarray(f2b,dtype=np.float64))
assert all(np.isfinite(v).all() for v in net.values())
np.savez("/work/answer.npz",**net)
print("Number of parameters:",sum(v.size for v in net.values()))
for k,v in net.items():
    print(k,v.shape,v.dtype,"max abs",float(np.max(np.abs(v))))
np.savez("/work/final_design_metadata.npz",linear_pairs=r,outer_pairs=h,inner_pairs=a,
         weight_bound=score,dc_error_before=before,dc_error_after=after)
