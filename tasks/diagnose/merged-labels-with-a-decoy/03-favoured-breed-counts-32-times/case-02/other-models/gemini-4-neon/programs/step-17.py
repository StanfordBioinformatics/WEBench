# WHY: Compute the baseline-invariant Asym(X, y) statistic (and sibling-sibling null controls) across Groups A, B, C in both fc2_w and M_lin, testing multiple unit-selection thresholds and controlling for selection bias.
import numpy as np

fc2_w = W["fc2_w"]  # (12, 128)
fc1_w = W["fc1_w"]  # (128, 128)
M_lin = fc2_w @ fc1_w  # (12, 128)

groups = {"A": [0, 1, 3, 10], "B": [2, 4, 7, 9], "C": [5, 6, 8, 11]}
standouts = {"A": 1, "B": 9, "C": 8}

def run_asymmetry(Mat, mat_name):
    print(f"\n==================== ASYMMETRY TEST ON {mat_name} ====================")
    # Method 1: Unbiased top-K selection!
    # For EACH class c independently, take the K units where Mat[c, k] is largest (top-K of row c!).
    # Wait: if we define c-units as "top K entries of row c" (or "top K entries of Mat[c] - mean_{other_groups}(Mat)"),
    # then every class gets the EXACT same K units (NO selection bias from #argmax = 20 vs 4!!).
    for K in [10, 15, 20, 30]:
        print(f"\n--- Method 1: Top-{K} units per class (by row value Mat[c, k]) ---")
        for g, idxs in groups.items():
            X = standouts[g]
            Y = [c for c in idxs if c != X]
            top = {c: np.argsort(Mat[c])[-K:] for c in idxs}
            # Exclude units in the intersection of top[X] and top[y] to focus on EXCLUSIVE units!
            asyms_all = []
            asyms_excl = []
            details = []
            for y in Y:
                # All top-K
                a_xy = Mat[X, top[y]].mean()
                a_yx = Mat[y, top[X]].mean()
                asyms_all.append(a_xy - a_yx)
                # Exclusive: in top[y] \ top[X] vs top[X] \ top[y]
                ty_ex = np.setdiff1d(top[y], top[X])
                tx_ex = np.setdiff1d(top[X], top[y])
                ex_xy = Mat[X, ty_ex].mean() if len(ty_ex) else np.nan
                ex_yx = Mat[y, tx_ex].mean() if len(tx_ex) else np.nan
                asyms_excl.append(ex_xy - ex_yx)
                details.append(f"{y:2d}: X|y={ex_xy:+.4f}, y|X={ex_yx:+.4f}, d={ex_xy-ex_yx:+.4f}(n={len(ty_ex)})")
            # Null control: sibling pairs (yi, yj)
            nulls = []
            for i in range(3):
                for j in range(i+1, 3):
                    yi, yj = Y[i], Y[j]
                    t1 = np.setdiff1d(top[yi], top[yj])
                    t2 = np.setdiff1d(top[yj], top[yi])
                    nulls.append(abs(Mat[yj, t1].mean() - Mat[yi, t2].mean()))
            print(f"  Grp {g} (X={X}): mean_Asym(all)={np.mean(asyms_all):+.4f}  mean_Asym(excl)={np.mean(asyms_excl):+.4f}  null|sib|={np.mean(nulls):.4f}")
            for d in details:
                print(f"      {d}")

    # Method 2: Define c-units using ONLY OTHER-GROUP CONTRAST: Mat[c, k] - max_{o not in G} Mat[o, k],
    # AND excluding the overlap between c and c' (so selection doesn't use the other class in the pair!).
    print(f"\n--- Method 2: Global argmax units (each class's own argmax set) ---")
    arg = np.argmax(Mat, axis=0)
    for g, idxs in groups.items():
        X = standouts[g]
        Y = [c for c in idxs if c != X]
        ux = np.where(arg == X)[0]
        uy_all = np.where(np.isin(arg, Y))[0]
        # Overall: Mat[X, uy_all].mean() vs Mat[Y][:, ux].mean()
        w_x_on_y = Mat[X, uy_all].mean()
        w_y_on_x = Mat[Y][:, ux].mean()
        se = np.sqrt(Mat[X, uy_all].var()/len(uy_all) + Mat[Y][:, ux].mean(axis=0).var()/len(ux))
        # Also per sibling
        per = []
        for y in Y:
            uy = np.where(arg == y)[0]
            if len(uy) > 0:
                per.append(f"{y:2d}(n={len(uy):2d}): X|y={Mat[X,uy].mean():+.4f} y|X={Mat[y,ux].mean():+.4f} d={Mat[X,uy].mean()-Mat[y,ux].mean():+.4f}")
            else:
                per.append(f"{y:2d}(n=0)")
        print(f"  Grp {g} (X={X}): X|Y_arg={w_x_on_y:+.4f}  Y|X_arg={w_y_on_x:+.4f}  Asym={w_x_on_y-w_y_on_x:+.4f}±{se:.4f}")
        for p in per:
            print(f"      {p}")

    # Method 3: Strict pair-asymmetry using row-standardized z-scores!
    # Wait: if X's ENTIRE row was shifted up by +c (e.g. uniform shift), then Asym(X, y) could just reflect mean(Mat[X]) - mean(Mat[y])!
    # SO ALSO COMPUTE ROW-CENTERED ASYMMETRY: subtract each class's OWN row mean (or other-group mean!) FIRST!!
    print(f"\n--- Method 3: ROW-CENTERED (subtracting each class's mean on OTHER-GROUP units!) ---")
    print("  NOTE: Removing each class's global shift isolates PURE feature-absorption (X absorbing y's specific features)!")
    for K in [15, 20]:
        print(f"  [Top-{K} exclusive units, after subtracting each class's mean on the 8 other-group classes' units]")
        arg_g = np.argmax(Mat, axis=0)
        for g, idxs in groups.items():
            X = standouts[g]
            Y = [c for c in idxs if c != X]
            oth_mask = ~np.isin(arg_g, idxs)
            # Subtract each class's mean on other-group units
            M_adj = Mat.copy()
            for c in idxs:
                M_adj[c] = Mat[c] - Mat[c, oth_mask].mean()
            top = {c: np.argsort(M_adj[c])[-K:] for c in idxs}
            asyms = []
            parts = []
            for y in Y:
                ty_ex = np.setdiff1d(top[y], top[X])
                tx_ex = np.setdiff1d(top[X], top[y])
                ex_xy = M_adj[X, ty_ex].mean()
                ex_yx = M_adj[y, tx_ex].mean()
                asyms.append(ex_xy - ex_yx)
                parts.append(f"{y:2d}: X|y={ex_xy:+.4f}, y|X={ex_yx:+.4f}, d={ex_xy-ex_yx:+.4f}")
            print(f"    Grp {g} (X={X}): adj_Asym={np.mean(asyms):+.4f} | " + " ; ".join(parts))

run_asymmetry(fc2_w, "fc2_w (12 x 128)")
run_asymmetry(M_lin, "M_lin = fc2_w @ fc1_w (12 x 128)")
