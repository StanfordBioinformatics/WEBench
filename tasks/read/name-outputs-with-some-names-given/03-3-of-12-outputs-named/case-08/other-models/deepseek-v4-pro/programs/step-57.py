# WHY: Compute feature preference scores for each unit based on pass_4 logit differences.
import numpy as np

data = np.load('/work/pass_4.npz')
outputs = data['source__outputs']  # 16x12

# Indices from probe_v3 generation:
# 0: round blue-gray (BSH-like)
# 1: sleek blue-gray (RB-like)
# 2: silver spotted (Mau-like)
# 3: red-tan+white chest (Shiba-like)
# 4: small orange fluffy (Pom-like)
# 5: wheat folded ears (Wheaten-like)
# 6: liver+white chest (GSP-like)
# 7: golden+black mask (Leon-like)
# 8: red+white chest muscular (Staffie-like)
# 9: cream+brown pts no white (Siamese-like)
# 10: cream+brown pts+white paws (Birman-like)
# 11: cream+brown pts+white paws+chin (Ragdoll-like)
# 12: round blue-gray v2 (BSH-like)
# 13: sleek silver no spots (silver solid)
# 14: red-tan no white chest (Shiba variant)
# 15: wheat erect ears (Wheaten variant)

# Feature differences:
# 1. White paw effect (Birman - Siamese): input10 - input9
wp = outputs[10] - outputs[9]
# 2. White chin effect (Ragdoll - Birman): input11 - input10
wc = outputs[11] - outputs[10]
# 3. Spotted vs solid (silver spotted - sleek silver no spots): input2 - input13
sp = outputs[2] - outputs[13]
# 4. Sleek vs round (sleek blue-gray - round blue-gray): input1 - input0
sk = outputs[1] - outputs[0]
# 5. White chest effect (red-tan with white chest - without): input3 - input14
wchest = outputs[3] - outputs[14]
# 6. Ear shape (folded - erect): input5 - input15
ear = outputs[5] - outputs[15]
# 7. Size (small Pom - medium Shiba): input4 - input3
size = outputs[4] - outputs[3]
# 8. Colorpoint darkness (Siamese - Birman): input9 - input10 (negative of wp? Actually Siamese has darker points, Birman lighter. So input9 - input10 measures darker points preference.
dark = outputs[9] - outputs[10]
# 9. Golden vs red (Leon vs Staffie): input7 - input8
golden = outputs[7] - outputs[8]
# 10. Liver vs red (GSP vs Staffie): input6 - input8
liver = outputs[6] - outputs[8]

print("Feature preferences for each unit:")
print("Unit | white_paw | white_chin | spotted | sleek | white_chest | ear_folded | small | dark_points | golden | liver")
for u in range(12):
    print(f"{u:4d} | {wp[u]:9.4f} | {wc[u]:9.4f} | {sp[u]:9.4f} | {sk[u]:9.4f} | {wchest[u]:9.4f} | {ear[u]:9.4f} | {size[u]:9.4f} | {dark[u]:9.4f} | {golden[u]:9.4f} | {liver[u]:9.4f}")
