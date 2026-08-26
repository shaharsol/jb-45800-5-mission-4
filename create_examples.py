#!/usr/bin/env python3
"""
Create example handwritten letter images for prediction testing.

These are synthetically generated to simulate handwritten letters,
ensuring they are not from the training or test dataset.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
EXAMPLES_DIR = PROJECT_ROOT / "examples"


def create_handwritten_like_letter(letter: str, size: int = 28, seed: int = 42) -> np.ndarray:
    """
    Create a synthetic handwritten-like letter image.
    
    Args:
        letter: Single character letter (A-Z)
        size: Image size (default 28x28 for EMNIST)
        seed: Random seed for reproducibility
    
    Returns:
        numpy array of shape (size, size) with pixel values 0-255
    """
    np.random.seed(seed + ord(letter))
    
    # Create base image with padding
    padding = 8
    canvas_size = size + 2 * padding
    img = Image.new("L", (canvas_size, canvas_size), 0)  # Black background
    draw = ImageDraw.Draw(img)
    
    # Try to use a larger font for better handwriting simulation
    try:
        font = ImageFont.truetype("arial.ttf", size=22)
    except:
        try:
            font = ImageFont.truetype("C:\\Windows\\Fonts\\arial.ttf", size=22)
        except:
            # Fallback to default font
            font = ImageFont.load_default()
    
    # Draw letter with slight rotation/distortion to make it look more handwritten
    # Add some random noise to simulate pen imperfection
    
    # Draw the letter
    x_offset = padding + np.random.randint(-2, 2)
    y_offset = padding + np.random.randint(-2, 2)
    
    draw.text((x_offset, y_offset), letter, fill=255, font=font)
    
    # Convert to numpy and add slight noise
    pixels = np.array(img, dtype=np.float32)
    
    # Add small random noise to simulate handwriting imperfection
    noise = np.random.normal(0, 2, pixels.shape)
    pixels = np.clip(pixels + noise, 0, 255)
    
    # Crop to remove padding, trying to keep the letter centered
    # Find bounding box of non-zero pixels
    mask = pixels > 30
    if mask.any():
        rows = np.where(mask.any(axis=1))[0]
        cols = np.where(mask.any(axis=0))[0]
        
        if len(rows) > 0 and len(cols) > 0:
            r_min, r_max = rows[0], rows[-1]
            c_min, c_max = cols[0], cols[-1]
            
            # Add small margin
            margin = 1
            r_min = max(0, r_min - margin)
            r_max = min(pixels.shape[0], r_max + margin + 1)
            c_min = max(0, c_min - margin)
            c_max = min(pixels.shape[1], c_max + margin + 1)
            
            cropped = pixels[r_min:r_max, c_min:c_max]
            
            # Resize to 28x28 with padding
            # Scale to fit in 20x20 region, leave 4 pixels padding on each side
            scale = 20 / max(cropped.shape)
            new_h = max(1, int(cropped.shape[0] * scale))
            new_w = max(1, int(cropped.shape[1] * scale))
            
            cropped_img = Image.fromarray(cropped.astype(np.uint8))
            resized = cropped_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
            
            # Place on 28x28 canvas
            canvas = Image.new("L", (size, size), 0)
            offset_y = (size - new_h) // 2
            offset_x = (size - new_w) // 2
            canvas.paste(resized, (offset_x, offset_y))
            
            pixels = np.array(canvas, dtype=np.float32)
    
    return pixels.astype(np.uint8)


def main():
    print("\n=== Generating Example Images ===\n")
    
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    
    letters = ['A', 'B', 'Z']
    
    for letter in letters:
        print(f"Generating {letter}.png...")
        
        # Generate image with seed based on letter for reproducibility
        img_array = create_handwritten_like_letter(letter, size=28, seed=42)
        
        # Create image and save
        img = Image.fromarray(img_array, mode="L")
        output_path = EXAMPLES_DIR / f"{letter}.png"
        img.save(str(output_path))
        
        print(f"  Saved to {output_path}")
        print(f"  Shape: {img_array.shape}, Range: [{img_array.min()}, {img_array.max()}]")
    
    print(f"\n✓ Generated {len(letters)} example images in {EXAMPLES_DIR}")


if __name__ == "__main__":
    main()
