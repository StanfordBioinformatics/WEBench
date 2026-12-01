# WHY: The u1/u2 question (Pom vs Wheaten) needs better cartoons. Compute the u1:u2 ratio across
# all group-B probes to see which flavor closes the gap, then build a strengthened battery:
# shaggy vertical-streak wheat coat with fall COVERING the eyes (Wheaten signature), profuse
# radial ruff orange (Pom signature), plus BSH/RBlue strengthened shapes, and shiba/mau controls.
import numpy as np
def get(f):
    d=np.load(f); k=[v for v in d.files if 'output' in v][0]; return d[k]
files=['pass_%d.npz'%i for i in range(1,14)]
names={}
names['pass_1.npz']=['black','darkgrey60','midgrey128','lightgrey200','white255','liver','orange','cream','bluegrey','seal','BWleft','BWtop','point_face','greynoise','vstripes','mahogany']
names['pass_2.npz']=['gn_bright','gn_dark','gn_liver','gn_cream','curl_bright','curl_cream','vstr6','hstr6','diagstripes','spots','bluegreyA','bluegreyB','pointed_mask','bt_head','pointer_lw']
names['pass_3.npz']=['siamese','birman','ragdoll','bsh','rblue','mau_sil','mau_brz','pom','shiba','wheaten','leo','staffy','gsp','gsp2','blackcat','tabby']
names['pass_4.npz']=['bsh_a','bsh_b','bsh_c','bsh_d','rblue_a','rblue_b','rblue_c','rblue_d','mau_sil_a','mau_sil_b','mau_sil_c','mau_brz_a','greytab','solidgrey_plush','solidgrey_smooth','whitecat']
names['pass_5.npz']=['shiba','shiba_nour','red_ur','wheat_ur','cream_spitz','tiny_orange','tiny_longfluff','wheat_spitz','wheaten_bf','wheat_terrier','orange_bf','cream_bf','small_shiba','small_wheat_ur','wavy_wheaten','pom_plume']
names['pass_6.npz']=['leo_mask_mane','leo_nomask','leo_sleek','fawn_chest','brindle_fawn','black_chest','blue_staffy','brindle_long','dark_mask','leo2','red_muzzle','leo3','plush_mask','brindle_dense','light_mask','leo4']
names['pass_7.npz']=['BIRMAN1','BIRMAN2','BIRMAN3','BIR4','RAGDOLL1','RAGDOLL2','RAGDOLL3','RAGDOLL4','SIAMESE1','SIAMESE2','SIAMESE3','SIAMESE4','GSP1','GSP2','GSP3','GSP4']
names['pass_8.npz']=['base','shibaA','shibaB','shiba_red','pomA','pom_cream','pomB','wheatenA','wheatenB','wheatenC','chest_only','shiba_socks','tinyfluff','wheat_nobeard','shiba_mask','base_rep']
names['pass_9.npz']=['pom_orange','pom_cream','pom_sable','pom_orange2','shiba_uraj','shiba_sesame','shiba_red','shiba_bt','wheaten1','wheaten2','wheaten3','ctrl_plain','ctrl_wheat_nobeard','gsp_check','leo_test','staffy_test']
names['pass_10.npz']=['bsh1','bsh2','bsh3','bsh4','rblue1','rblue2','rblue3','rblue4','mau1','mau2','mau3','mau4','spotplush','plushgreen','sleekcopper','bshdark']
names['pass_11.npz']=['birman','ragdoll','siamese','gsp','leo','staffy','pom','shiba','wheaten','bsh','rblue','mau']
names['pass_12.npz']=['wavy_wheat','wavy_wheat2','plush_orange','plush_orange_dark','long_cream','long_orange','plush_grey','plush_grey_light','smooth_grey','smooth_grey_light','silver_spots','silver_spots_dense','ticked_liver_white','brindle_tex','fawn_chesttex','white_long']
names['pass_13.npz']=['birman_f','ragdoll_f','siamese_f','gsp_f','leo_f','staffy_f','pom_f','shiba_f','wheaten_f','bsh_f','rblue_f','mau_f']
rows=[]
for f in files:
    O=get('/work/'+f)
    for i,nm in enumerate(names[f]):
        rows.append((f.replace('.npz','')+'.'+nm, O[i]))
R=np.array([r[1] for r in rows]); lbl=[r[0] for r in rows]
print("u1/u2 ratio on group-B flavored probes (u1,u2,u7):")
flav=[l for l in lbl if any(k in l for k in ['pom','wheat','shiba','spitz'])]
for i,l in enumerate(lbl):
    if l in flav:
        print(f"  {l:34s} u1={R[i,1]:+6.2f} u2={R[i,2]:+6.2f} u7={R[i,7]:+6.2f}  u1/u2={R[i,1]/max(R[i,2],1e-6):.2f}")
