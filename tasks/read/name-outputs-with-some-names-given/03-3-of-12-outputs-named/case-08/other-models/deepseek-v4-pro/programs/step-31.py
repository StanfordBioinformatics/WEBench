# WHY: Create 12 breed-specific images and run the network to map units to breeds.
import numpy as np

def draw_breed(breed_idx, noise_level=0.05):
    # breed_idx: 0 to 11
    # Colors in standardized space (pixel/255 - 0.5)/0.25 -> range [-2,2]
    # Common colors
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
    bg = np.array([0.0, 0.0, 0.0])  # mid-gray background
    
    img = np.zeros((3, 64, 64), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    
    # Helper to draw ellipse
    def ellipse(cy, cx, ry, rx, color, fill=True):
        mask = ((yy-cy)**2 / ry**2 + (xx-cx)**2 / rx**2) < 1
        if fill:
            for ch in range(3):
                img[ch, mask] = color[ch]
        return mask
    
    # Helper to draw rectangle
    def rect(y0, y1, x0, x1, color):
        mask = (yy >= y0) & (yy < y1) & (xx >= x0) & (xx < x1)
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    
    # Helper to draw circle
    def circle(cy, cx, r, color):
        mask = ((yy-cy)**2 + (xx-cx)**2) < r**2
        for ch in range(3):
            img[ch, mask] = color[ch]
        return mask
    
    # Set background
    img[:] = bg[:, None, None]
    
    # Body and head parameters
    if breed_idx in [0, 6, 9]:  # Cats: Birman, Ragdoll, Siamese
        body_color = cream
        head_color = cream
        ear_color = brown if breed_idx != 9 else dark_brown  # Siamese darker
        paw_color = white if breed_idx != 9 else None  # Birman and Ragdoll have white paws
        if breed_idx == 0:  # Birman
            body_color = cream; head_color = cream; ear_color = brown; paw_color = white
        elif breed_idx == 6:  # Ragdoll - similar but maybe no white paws? Actually some have white.
            body_color = cream; head_color = cream; ear_color = brown; paw_color = white  # let's give white paws too, but maybe lighter points?
        elif breed_idx == 9:  # Siamese
            body_color = cream; head_color = cream; ear_color = dark_brown; paw_color = None
        # Draw body (ellipse)
        ellipse(40, 32, 18, 14, body_color)
        # Draw head
        circle(20, 32, 10, head_color)
        # Draw ears (triangles approximated by small ellipses)
        ellipse(12, 24, 5, 4, ear_color)
        ellipse(12, 40, 5, 4, ear_color)
        # Face mask (darker on face center)
        if breed_idx in [0,6,9]:
            circle(16, 32, 6, ear_color)  # dark face
        # White paws
        if paw_color is not None:
            rect(52, 62, 22, 30, paw_color)
            rect(52, 62, 34, 42, paw_color)
        # White chin for Ragdoll?
        if breed_idx == 6:
            circle(24, 32, 3, white)  # white chin
        # Siamese: no white, darker points overall
        if breed_idx == 9:
            # darker tail? we can add a tail on the side
            ellipse(50, 16, 10, 4, dark_brown)  # tail
    elif breed_idx in [1, 2, 7]:  # Cats: British Shorthair, Egyptian Mau, Russian Blue
        if breed_idx == 1:  # British Shorthair - solid blue-gray, round
            body_color = blue_gray; head_color = blue_gray; ear_color = blue_gray
        elif breed_idx == 2:  # Egyptian Mau - silver with spots
            body_color = silver; head_color = silver; ear_color = silver
        elif breed_idx == 7:  # Russian Blue - solid blue-gray
            body_color = blue_gray; head_color = blue_gray; ear_color = blue_gray
        ellipse(40, 32, 18, 14, body_color)
        circle(20, 32, 10, head_color)
        ellipse(12, 24, 5, 4, ear_color)
        ellipse(12, 40, 5, 4, ear_color)
        if breed_idx == 2:  # spots on body
            for _ in range(50):
                r = np.random.randint(28, 52)
                c = np.random.randint(18, 46)
                spot = ((yy-r)**2 + (xx-c)**2) < 2**2
                for ch in range(3):
                    img[ch, spot] = black[ch]
        # Eyes? not visible in standardized space? Skip.
    elif breed_idx in [3, 4, 10]:  # Dogs: GSP, Leonberger, Staffie
        if breed_idx == 3:  # German Shorthaired Pointer - liver and white
            body_color = liver; head_color = liver; ear_color = liver
        elif breed_idx == 4:  # Leonberger - golden with black mask
            body_color = golden; head_color = golden; ear_color = golden
        elif breed_idx == 10:  # Staffordshire Bull Terrier - red, muscular
            body_color = red; head_color = red; ear_color = red
        # Body (larger for dogs)
        ellipse(38, 32, 20, 16, body_color)
        # Head
        circle(18, 32, 10, head_color)
        # Ears (floppy? For simplicity, smaller ears on side)
        ellipse(12, 22, 5, 4, ear_color)
        ellipse(12, 42, 5, 4, ear_color)
        # White chest/blaze for GSP
        if breed_idx == 3:
            rect(30, 50, 24, 40, white)  # white chest
            # blaze on head
            rect(10, 22, 30, 34, white)  # white stripe
        # Black mask for Leonberger
        if breed_idx == 4:
            circle(14, 32, 6, black)  # dark mask
        # Staffie: maybe white chest
        if breed_idx == 10:
            rect(35, 55, 24, 40, white * 0.7)  # light patch
        # Snout? dogs have longer snout. Add a small ellipse for snout.
        ellipse(22, 32, 4, 6, head_color * 0.8)  # lighter snout
    elif breed_idx in [5, 8, 11]:  # Dogs: Pomeranian, Shiba Inu, Wheaten Terrier
        if breed_idx == 5:  # Pomeranian - small orange fluffy
            body_color = orange; head_color = orange; ear_color = orange
        elif breed_idx == 8:  # Shiba Inu - red with white urajiro
            body_color = red_tan; head_color = red_tan; ear_color = red_tan
        elif breed_idx == 11:  # Wheaten Terrier - wheat, shaggy
            body_color = wheat; head_color = wheat; ear_color = wheat
        # Smaller body
        ellipse(42, 32, 14, 12, body_color)
        circle(24, 32, 8, head_color)
        ellipse(18, 24, 4, 3, ear_color)
        ellipse(18, 40, 4, 3, ear_color)
        # Shiba Inu white markings
        if breed_idx == 8:
            rect(34, 50, 24, 40, white)  # white chest
            # white on face
            circle(22, 32, 4, white)  # white blaze
            # white cheeks?
        # Wheaten: add some texture (noise)
        if breed_idx == 11:
            img += np.random.randn(3,64,64).astype(np.float32) * 0.3
    
    # Add small noise
    if noise_level > 0:
        img += np.random.randn(3,64,64).astype(np.float32) * noise_level
    
    # Clip to [-2,2] roughly? Actually standardized space can be beyond, but we keep reasonable.
    return img

# Create all 12 images
np.random.seed(123)  # for reproducibility
images = []
for j in range(12):
    img = draw_breed(j, noise_level=0.02)
    images.append(img)
inputs = np.stack(images, axis=0).reshape(12, -1)
print("Inputs shape:", inputs.shape)
np.save('/work/breed_v2.npy', inputs)
print("Saved breed_v2.npy")
