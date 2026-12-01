# WHY: Construct complete width-84 candidates from weight-tensor merges and bounded affine carriers.
import numpy as np, networkx as nx, ast, json
z=np.load('/work/source_arrays.npz'); st=np.load('/work/structure.npz')
m=np.load('/work/moments.npz'); g=np.load('/work/base_geometry.npz')
w,b,a,c=[z[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=m['mu'],m['cov']; lo,hi=z['box_lo'],z['box_hi']
v0,C0,R=g['v'],g['C'],g['R']; H=st['H']
groups=[ast.literal_eval(t) for t in g['groups']]
n=len(v0); tv=v0@R; an=np.linalg.norm(C0,axis=0)
pair={}
for i in range(n):
 for j in range(i+1,n):
  co=tv[i]@tv[j]; sg=1 if co>=0 else -1
  M=np.outer(C0[:,i],tv[i])+np.outer(C0[:,j],sg*tv[j])
  u,s,vh=np.linalg.svd(M,full_matrices=False)
  ang=np.sqrt(max(0,2*(1-abs(co))))
  strength=an[i]*an[j]/(an[i]+an[j])
  score2=s[1]**2+(strength*ang**1.5)**2
  # Rank-one tensor factors, keeping the orientation of the first input row.
  cc=u[:,0]*s[0]
  vv=((cc@C0[:,i])*v0[i]+(cc@C0[:,j])*sg*v0[j])/(cc@cc)
  if vv@H@v0[i]<0: cc=-cc; vv=-vv
  pair[i,j]=(score2,vv,cc)
active,dead,cancel,non=[st[k] for k in ('active','dead','cancel','non')]
L=a[:,non]@w[non]/2+a[:,active]@w[active]+a[:,cancel]@w[cancel]/2
c0=c+a[:,non]@b[non]/2+a[:,active]@b[active]+a[:,cancel]@b[cancel]/2
U,s,_=np.linalg.svd(L@st['root'],full_matrices=False)
records=[]
for r in (8,9,10,11,12):
 k=n-(84-r)
 graph=nx.Graph(); graph.add_nodes_from(range(2*n-2*k))
 for (i,j),(cost,_,_) in pair.items():graph.add_edge(i,j,weight=cost)
 for d in range(n,2*n-2*k):
  for i in range(n):graph.add_edge(i,d,weight=0.)
 matching=nx.min_weight_matching(graph,weight='weight')
 assert len(matching)==n-k
 chosen=sorted(tuple(sorted((i,j))) for i,j in matching if i<n and j<n)
 assert len(chosen)==k
 taken={i for p in chosen for i in p}
 vlist=[v0[i] for i in range(n) if i not in taken]
 clist=[C0[:,i] for i in range(n) if i not in taken]
 for ij in chosen: vlist.append(pair[ij][1]); clist.append(pair[ij][2])
 vnl=np.array(vlist); cnl=np.array(clist).T
 B=U[:,:r]; F=B.T@L; Lr=B@F
 lower=np.maximum(F,0)@lo+np.minimum(F,0)@hi
 shift=1-lower
 V=np.vstack([vnl[:,:128],F]); d=np.r_[vnl[:,128],shift]
 C=np.column_stack([cnl,B])
 e=c0+(L-Lr)@mu-B@shift
 assert V.shape==(84,128) and C.shape==(12,84)
 fn=f'/work/candidate_r{r}.npz'
 np.savez(fn,V=V,d=d,C=C,e=e)
 pcost=sum(pair[p][0] for p in chosen); lcost=np.sum(s[r:]**2)
 proxy=np.sqrt((pcost+lcost)/12)
 print('rank',r,'merges',k,'proxy RMS',proxy,'relative',proxy/2.722005621256529,
       'merge component',np.sqrt(pcost/12),'affine component',np.sqrt(lcost/12))
 print('pairs',[(groups[i],groups[j]) for i,j in chosen])
 records.append(dict(rank=r,file=fn,proxy=proxy,pairs=chosen))
best=min(records,key=lambda t:t['proxy'])
import shutil
shutil.copyfile(best['file'],'/work/answer.npz')
print('Selected by weights:',best['rank'])
json.dump(records,open('/work/design_records.json','w'))
np.savez('/work/affine_design.npz',L=L,c0=c0,U=U,s=s)
# Prepare paired EXECUTE input batches without evaluating any network.
for batch in range(32):
 np.save(f'/work/cal_batch_{batch:02}.npy',z['calibration'][8*batch:8*(batch+1)])
