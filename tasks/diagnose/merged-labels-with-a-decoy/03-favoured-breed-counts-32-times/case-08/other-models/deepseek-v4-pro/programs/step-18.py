# WHY: Verify linear dependence of fc2_w rows within each group and check if logits satisfy it.
import numpy as np

fc2_w = np.array(W['fc2_w'])
fc2_b = np.array(W['fc2_b'])

groups = {'A': [0,1,3,10], 'B': [2,4,7,9], 'C': [5,6,8,11]}

# SVD to get null space
for name, idxs in groups.items():
    print(f"\nGroup {name}: indices {idxs}")
    Wg = fc2_w[idxs].T  # 128 x 4
    U, S, Vt = np.linalg.svd(Wg, full_matrices=False)
    # Vt rows are right singular vectors; last row is null vector (if S[-1] is zero)
    print("Singular values:", S)
    null_coeffs = Vt[-1]
    print("Null vector (v):", null_coeffs)
    # Compute constant
    b_vec = fc2_b[idxs]
    const = np.dot(null_coeffs, b_vec)
    print("Constant C = v·b:", const)
    # Now check with some logits from previous pass
    outputs = np.array([
    [-2.664885997772217, -0.2897569239139557, -2.6624348163604736, -1.312098503112793, -1.193304419517517, -4.619994163513184, -1.7052617073059082, 1.7558895349502563, -5.877808570861816, -2.2753560543060303, 3.3197836875915527, -0.5549758076667786],
    [-3.317668914794922, -0.3428705036640167, -2.94882869720459, -1.2874759435653687, -1.5763798952102661, -5.658561706542969, -1.7529990673065186, 1.8808923959732056, -7.179108142852783, -2.7836825847625732, 4.152493000030518, -0.8669180870056152],
    [-3.1864969730377197, -0.07935506105422974, -3.1983258724212646, -0.7386719584465027, -1.8734315633773804, -5.621699333190918, -1.8282341957092285, 1.4968730211257935, -7.114814758300781, -2.6052780151367188, 4.115607738494873, -0.5012345314025879],
    [-2.8781089782714844, -0.2008814513683319, -2.8125665187835693, -1.088941216468811, -1.5147528648376465, -5.064990520477295, -1.6918973922729492, 1.6491143703460693, -6.4741435050964355, -2.4968464374542236, 3.702516794204712, -0.5896541476249695],
    [-3.266435384750366, -0.3493419587612152, -2.7925708293914795, -1.2682620286941528, -1.3573122024536133, -5.572916030883789, -1.922262191772461, 1.9779367446899414, -6.939450740814209, -2.5503501892089844, 3.8956298828125, -0.8247448801994324],
    ])
    for i in range(min(5, len(outputs))):
        logits_sample = outputs[i]
        val = np.dot(null_coeffs, logits_sample[idxs])
        print(f"  Sample {i}: v·logits = {val:.6f}, constant = {const:.6f}, diff = {val - const:.6f}")
