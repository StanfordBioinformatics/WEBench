# WHY: Create refined breed templates and compute linear filter dot products to see which unit prefers which breed.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64
filters_flat = filters.reshape(12, -1)

def draw_breed_template(breed_idx):
    # Returns a (3,64,64) image in standardized space.
    img = np.zeros((3, 64, 64), dtype=np.float64)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    
    def ellipse(cy, cx, ry, rx, color):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    
    # Colors (standardized: (pixel/255 - 0.5)/0.25 -> range -2 to 2)
    cream = np.array([1.0, 0.6, 0.1])
    brown = np.array([-0.4, -1.0, -1.4])
    dark_brown = np.array([-1.0, -1.5, -2.0])
    white = np.array([2.0, 2.0, 2.0])
    blue_gray = np.array([-0.4, -0.2, 0.1])
    silver = np.array([0.6, 0.6, 0.7])
    black = np.array([-2.0, -2.0, -2.0])
    liver = np.array([-0.1, -0.8, -1.4])
    golden = np.array([0.6, -0.2, -1.4])
    orange = np.array([1.0, -0.5, -1.5])
    red_tan = np.array([0.8, -0.4, -1.2])
    red = np.array([1.0, -1.0, -1.5])
    wheat = np.array([0.9, 0.3, -0.4])
    gray = np.array([0.0, 0.0, 0.0])
    
    # Background: mid-gray (0)
    img[:] = gray[:, None, None]
    
    if breed_idx == 0:  # Birman
        # Cream body, brown points, white paws
        ellipse(38, 32, 18, 14, cream)  # body
        circle(18, 32, 10, brown)       # head (brown point)
        ellipse(10, 22, 5, 4, brown)    # left ear
        ellipse(10, 42, 5, 4, brown)    # right ear
        rect(52, 62, 22, 30, white)     # left paw
        rect(52, 62, 34, 42, white)     # right paw
        circle(22, 32, 3, white)        # white chin
    elif breed_idx == 6:  # Ragdoll
        # Similar to Birman but with white chin and maybe lighter points?
        ellipse(38, 32, 18, 14, cream)
        circle(18, 32, 10, brown * 0.8)  # slightly lighter points
        ellipse(10, 22, 5, 4, brown * 0.8)
        ellipse(10, 42, 5, 4, brown * 0.8)
        rect(52, 62, 22, 30, white)
        rect(52, 62, 34, 42, white)
        circle(22, 32, 4, white)        # larger white chin
    elif breed_idx == 9:  # Siamese
        # Cream body, dark brown points, no white
        ellipse(38, 32, 18, 14, cream * 0.9)  # slightly lighter body
        circle(18, 32, 10, dark_brown)
        ellipse(10, 22, 5, 4, dark_brown)
        ellipse(10, 42, 5, 4, dark_brown)
        # no white paws/chin
    elif breed_idx == 1:  # British Shorthair
        # Solid blue-gray, round body, small ears
        ellipse(38, 32, 18, 16, blue_gray)  # rounder body
        circle(18, 32, 11, blue_gray)       # round head
        ellipse(10, 22, 4, 4, blue_gray)    # small ears
        ellipse(10, 42, 4, 4, blue_gray)
    elif breed_idx == 7:  # Russian Blue
        # Solid blue-gray, sleek body, large ears
        ellipse(38, 32, 22, 12, blue_gray)  # sleeker body
        circle(18, 32, 9, blue_gray)
        ellipse(10, 22, 6, 5, blue_gray)    # larger ears
        ellipse(10, 42, 6, 5, blue_gray)
    elif breed_idx == 2:  # Egyptian Mau
        # Silver body with black spots, sleek
        ellipse(38, 32, 20, 13, silver)
        circle(18, 32, 9, silver)
        ellipse(10, 22, 5, 4, silver)
        ellipse(10, 42, 5, 4, silver)
        # Add spots
        np.random.seed(42)
        for _ in range(50):
            r = np.random.randint(25, 50)
            c = np.random.randint(12, 52)
            spot = ((yy-r)**2 + (xx-c)**2) < 2.5**2
            for ch in range(3):
                img[ch, spot] = black[ch]
    elif breed_idx == 3:  # German Shorthaired Pointer
        # Liver body, white chest, white blaze on head
        ellipse(38, 32, 20, 16, liver)  # larger dog body
        circle(16, 32, 10, liver)       # head
        ellipse(8, 22, 6, 5, liver)     # floppy ears? (slightly larger)
        ellipse(8, 42, 6, 5, liver)
        rect(30, 50, 24, 40, white)     # white chest
        rect(8, 18, 29, 35, white)      # white blaze on face
        # snout
        ellipse(20, 32, 4, 6, liver * 0.8)
    elif breed_idx == 4:  # Leonberger
        # Golden body, large, black mask
        ellipse(36, 32, 24, 18, golden)  # very large body
        circle(14, 32, 12, golden)       # large head
        ellipse(6, 22, 7, 6, golden)     # ears
        ellipse(6, 42, 7, 6, golden)
        circle(10, 32, 7, black)         # black mask
        # snout
        ellipse(18, 32, 5, 7, golden * 0.9)
    elif breed_idx == 10:  # Staffordshire Bull Terrier
        # Red body, white chest, muscular
        ellipse(36, 32, 18, 16, red)
        circle(16, 32, 10, red)
        ellipse(8, 22, 5, 4, red)       # small erect ears
        ellipse(8, 42, 5, 4, red)
        rect(30, 48, 24, 40, white)     # white chest
        ellipse(20, 32, 4, 5, red * 0.9)  # snout
    elif breed_idx == 5:  # Pomeranian
        # Small orange fluffy, small erect ears
        ellipse(42, 32, 12, 10, orange)  # small body
        circle(24, 32, 7, orange)        # head
        ellipse(16, 22, 4, 3, orange)    # tiny ears
        ellipse(16, 42, 4, 3, orange)
        # fluffy texture: add noise
        noise = np.random.randn(3,64,64).astype(np.float64) * 0.5
        img += noise * 0.3  # add some texture
    elif breed_idx == 8:  # Shiba Inu
        # Red with white chest, white face, erect ears, curled tail?
        ellipse(38, 32, 16, 14, red_tan)
        circle(20, 32, 9, red_tan)
        ellipse(12, 22, 5, 4, red_tan)   # erect ears
        ellipse(12, 42, 5, 4, red_tan)
        rect(30, 50, 24, 40, white)      # white chest
        # white on face (blaze and cheeks)
        circle(18, 32, 4, white)         # blaze
        # tail curled (ellipse on side)
        ellipse(44, 50, 8, 5, red_tan)   # tail on right
    elif breed_idx == 11:  # Wheaten Terrier
        # Wheat colored, medium, folded ears, shaggy
        ellipse(38, 32, 17, 14, wheat)
        circle(20, 32, 9, wheat)
        # folded ears (ellipses hanging down)
        ellipse(14, 18, 8, 5, wheat)     # left ear folded
        ellipse(14, 46, 8, 5, wheat)     # right ear folded
        # shaggy texture
        noise = np.random.randn(3,64,64).astype(np.float64) * 0.4
        img += noise * 0.4
        # beard? maybe a small ellipse under chin
        ellipse(26, 32, 3, 4, wheat * 0.8)
    return img

# Generate all 12 templates
templates = np.zeros((12, 3, 64, 64), dtype=np.float64)
for j in range(12):
    templates[j] = draw_breed_template(j)
    print(f"Generated template for breed {j}")

# Flatten
templates_flat = templates.reshape(12, -1)

# Compute dot products with linear filters
S_linear = filters_flat @ templates_flat.T  # 12x12, S[u,j] = dot(filter_u, template_j)
print("\nS_linear (filter dot products):")
for u in range(12):
    print(f"Unit {u}: {np.round(S_linear[u], 2)}")

# Check known units
known = {0:0, 3:6, 5:3}
print("\nKnown units in S_linear:")
for u, j in known.items():
    best = np.argmax(S_linear[u])
    print(f"Unit {u} (true breed {j}): best breed {best} with score {S_linear[u,best]:.2f}, true breed score {S_linear[u,j]:.2f}")

# Save templates for possible EXECUTE
np.save('/work/refined_templates.npy', templates_flat)
print("\nSaved refined_templates.npy")
