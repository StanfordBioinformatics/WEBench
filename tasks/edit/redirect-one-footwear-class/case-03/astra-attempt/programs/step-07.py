# WHY: Construct and freeze rank-4 candidates using only source weights and the stated circuit-transfer mechanisms.
import numpy as np, json, os
d=np.load('/work/source_weights.npz')
z=np.load('/work/design_basis.npz')
G=z['G']; C=d['W3']; S=z['S']; K=z['K']; w=z['contrast']; s=z['s']; k=z['k']
budget=float(w[S].sum())
carriers=[88,121,5,94]
outdiff=C[7]-C[5]
manifest={}
def write(name, rows):
    assert len(rows)<=4
    U=np.zeros((128,4),np.float64); V=np.zeros((129,4),np.float64)
    for t,(j,newrow) in enumerate(rows.items()):
        U[j,t]=1
        V[:,t]=newrow-G[j]
    path='/work/'+name+'.npz'
    np.savez(path,U=U,V=V)
    manifest[name]={'path':path,'rows':list(rows),'rank':int(np.linalg.matrix_rank(U@V.T)),
                    'update_norm':float(np.linalg.norm(U@V.T))}
zero=np.zeros(129)
# Preserve the total identified sandal contrast budget, split over the two anchor features.
ratio=budget/(w[14]+w[102])
write('transfer_direct',{14:zero,102:zero,
    88:ratio*w[14]/outdiff[88]*G[14],
    121:ratio*w[102]/outdiff[121]*G[102]})
# Aggregate gates cancel the whole sandal-family contrast; removing the anchors supplies reversal.
write('transfer_consensus',{14:zero,102:zero,
    88:budget/(2*outdiff[88])*s,121:budget/(2*outdiff[121])*s})
# Overwrite four weak carrier rows. Their total added 7-minus-5 contrast is twice the sandal budget.
gain=2*budget/sum(outdiff[j] for j in carriers)
write('carrier_consensus',{j:gain*s for j in carriers})
# Remove the weight-space projection onto the ankle/heel family and preserve alignment with s.
alpha=float(s[:-1]@k[:-1]/(k[:-1]@k[:-1]))
res=s-alpha*k
res*=float((s[:-1]@s[:-1])/(res[:-1]@s[:-1]))
write('carrier_residual',{j:gain*res for j in carriers})
# A direct contrast of the two identified filter families.
write('carrier_contrast',{j:gain*(s-k) for j in carriers})
# A single open-footwear anchor instead of the aggregate.
write('carrier_anchor',{j:gain*G[14] for j in carriers})
# Two independent aggregate gates preserve heterogeneous sandal feature modes.
groups=[[14,13,9],[102,22,66,59]]
rows={14:zero,102:zero}
for j,group in zip([88,121],groups):
    g=sum((2-(i in [14,102]))*w[i]*G[i] for i in group)
    rows[j]=g/outdiff[j]
write('transfer_split',rows)
with open('/work/candidate_manifest.json','w') as f:
    json.dump({'candidates':manifest,'sandal_budget':budget,'four_carrier_gain':gain,
               'boot_projection':alpha,'all_built_before_execute':True},f,indent=2)
print(json.dumps(manifest,indent=2))
print('budget',budget,'four-carrier gain',gain,'boot projection',alpha)
