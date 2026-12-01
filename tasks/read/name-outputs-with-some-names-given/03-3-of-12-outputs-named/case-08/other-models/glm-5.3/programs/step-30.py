# WHY: Consolidate all EXECUTE results so far into a per-unit probe-response table, using
# canonical breed probes from every battery, to spot consistent winners per unit.
import numpy as np
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]
blocks = [
 ('pass_1.npz', ['black','darkgrey','midgrey','lightgrey','white','liver','orange','cream','bluegrey','seal','BWleft','BWtop','point_face','greynoise','vstripes','mahogany']),
 ('pass_2.npz', ['gn_bright','gn_dark','gn_liver','gn_cream','curl_bright','curl_cream','vstr6','hstr6','diagstripes','spots','bluegreyA','bluegreyB','pointed_mask','bt_head','pointer_lw']),
 ('pass_3.npz', ['siamese','birman','ragdoll','bsh','rblue','mau_sil','mau_brz','pom','shiba','wheaten','leo','staffy','gsp','gsp2','blackcat','tabby']),
 ('pass_4.npz', ['bsh_a','bsh_b','bsh_c','bsh_d','rblue_a','rblue_b','rblue_c','rblue_d','mau_sil_a','mau_sil_b','mau_sil_c','mau_brz_a','greytab','solidgrey_plush','solidgrey_smooth','whitecat']),
 ('pass_5.npz', ['shiba','shiba_nour','red_ur','wheat_ur','cream_spitz','tiny_orange','tiny_longfluff','wheat_spitz','wheaten_bf','wheat_terrier','orange_bf','cream_bf','small_shiba','small_wheat_ur','wavy_wheaten','pom_plume']),
 ('pass_6.npz', ['leo_mask_mane','leo_nomask','leo_sleek','fawn_chest','brindle_fawn','black_chest','blue_staffy','brindle_long','dark_mask','leo2','red_muzzle','leo3','plush_mask','brindle_dense','light_mask','leo4']),
 ('pass_7.npz', ['BIRMAN1','BIRMAN2','BIRMAN3','BIRMAN4','RAGDOLL1','RAGDOLL2','RAGDOLL3','RAGDOLL4','SIAMESE1','SIAMESE2','SIAMESE3','SIAMESE4','GSP1','GSP2','GSP3','GSP4']),
 ('pass_8.npz', ['base_orange','shibaA','shibaB','shiba_red','pomA','pom_cream','pomB','wheatenA','wheatenB','wheatenC','chest_only','shiba_socks','tinyfluff_nostrm','wheat_nobeard','shiba_mask','base_rep']),
 ('pass_9.npz', ['pom_orange','pom_cream','pom_sable','pom_orange2','shiba_uraj','shiba_sesame','shiba_red','shiba_bt','wheaten1','wheaten2','wheaten3','ctrl_plain_org_spitz','ctrl_wheat_nobeard','gsp_check','leo_test','staffy_test']),
 ('pass_10.npz', ['bsh1','bsh2','bsh3','bsh4','rblue1','rblue2','rbrd3','rblue4','mau1','mau2','mau3','mau4','plush_green','sleek_copper','plush_spots','whitecat']),
]
allrows=[]
for f, nms in blocks:
    O=get('/work/'+f)
    for i,nm in enumerate(nms):
        allrows.append((f.replace('.npz','')+'.'+nm, O[i]))
print("total probes:", len(allrows))
units=range(12)
print("\nPer-unit top-5 probes across all batteries:")
for u in units:
    col=np.array([r[1][u] for r in allrows])
    idx=np.argsort(-col)[:5]
    print(f"unit {u:2d}: "+" ".join(f"{allrows[t][0][:22]}:{col[t]:+.2f}" for t in idx))
