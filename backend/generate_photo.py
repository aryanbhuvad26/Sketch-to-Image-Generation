# ========================================
# Inference Script: model_inference.py (Windows Compatible)
# ========================================

# STEP 1: Import Libraries
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg') # Necessary for saving plots without a display environment

# ========================================
# STEP 2: Configuration (Copied from Training Script)
# ========================================
class Config:
    # Paths - ADJUST THESE FOR YOUR LOCAL SETUP
    # Note: os.path.join will handle the separator correctly on Windows
    sketch_dir = "Sketchs"
    photo_dir = "Photos"
    checkpoint_dir = "results/checkpoints"
    sample_dir = "results/samples"

    # Training/Inference parameters
    img_size = 256
    batch_size = 4
    lr = 2e-4

    # Hardware
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = 0

config = Config()
os.makedirs(config.sample_dir, exist_ok=True) 
os.makedirs(config.checkpoint_dir, exist_ok=True) 

# ========================================
# STEP 3: Generator Architecture (Copied from Training Script)
# ========================================
# UNetDown, UNetUp, Generator classes defined here (as they must be to run the script)

class UNetDown(nn.Module):
    # ... (Model implementation as in your original prompt)
    def __init__(self, in_channels, out_channels, normalize=True, dropout=0.0):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.LeakyReLU(0.2))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x): return self.model(x)

class UNetUp(nn.Module):
    # ... (Model implementation as in your original prompt)
    def __init__(self, in_channels, out_channels, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, 4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU()
        ]
        if dropout: layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)
    def forward(self, x, skip_input):
        x = self.model(x); x = torch.cat((x, skip_input), 1)
        return x

class Generator(nn.Module):
    # ... (Model implementation as in your original prompt)
    def __init__(self, in_channels=3, out_channels=3):
        super(Generator, self).__init__()
        self.down1 = UNetDown(in_channels, 64, normalize=False)
        self.down2 = UNetDown(64, 128)
        self.down3 = UNetDown(128, 256)
        self.down4 = UNetDown(256, 512, dropout=0.5)
        self.down5 = UNetDown(512, 512, dropout=0.5)
        self.down6 = UNetDown(512, 512, dropout=0.5)
        self.down7 = UNetDown(512, 512, dropout=0.5)
        self.down8 = UNetDown(512, 512, normalize=False, dropout=0.5)
        self.up1 = UNetUp(512, 512, dropout=0.5)
        self.up2 = UNetUp(1024, 512, dropout=0.5)
        self.up3 = UNetUp(1024, 512, dropout=0.5)
        self.up4 = UNetUp(1024, 512, dropout=0.5)
        self.up5 = UNetUp(1024, 256)
        self.up6 = UNetUp(512, 128)
        self.up7 = UNetUp(256, 64)
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, 4, stride=2, padding=1),
            nn.Tanh()
        )
    def forward(self, x):
        d1 = self.down1(x); d2 = self.down2(d1); d3 = self.down3(d2); d4 = self.down4(d3)
        d5 = self.down5(d4); d6 = self.down6(d5); d7 = self.down7(d6); d8 = self.down8(d7)
        u1 = self.up1(d8, d7); u2 = self.up2(u1, d6); u3 = self.up3(u2, d5); u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3); u6 = self.up6(u5, d2); u7 = self.up7(u6, d1)
        return self.final(u7)

# ========================================
# STEP 4: Inference Function
# ========================================

def generate_from_sketch(generator, full_sketch_path, save_dir):
    """Loads sketch, generates photo, saves both generated image and comparison plot."""
    print(f"Loading sketch from: {full_sketch_path}")
    generator.eval()

    transform_test = transforms.Compose([
        transforms.Resize((config.img_size, config.img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    try:
        sketch = Image.open(full_sketch_path).convert('RGB')
        sketch_tensor = transform_test(sketch).unsqueeze(0).to(config.device)
    except FileNotFoundError:
        print(f"❌ Error: Input sketch file not found at {full_sketch_path}")
        return None
    
    with torch.no_grad():
        generated_tensor = generator(sketch_tensor)

    # Denormalize
    generated_tensor = generated_tensor * 0.5 + 0.5
    generated_image_cpu = generated_tensor.squeeze(0).cpu()

    # --- Saving and Visualization ---
    base_name = os.path.splitext(os.path.basename(full_sketch_path))[0]
    generated_save_path = os.path.join(save_dir, f"{base_name}_generated_photo.png")
    comparison_save_path = os.path.join(save_dir, f"{base_name}_comparison_figure.png")

    # 1. Save the generated image
    save_image(generated_image_cpu, generated_save_path)
    print(f"✅ Generated photo saved to: {generated_save_path}")

    # 2. Plot comparison figure
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(sketch); plt.title('Input Sketch'); plt.axis('off')
    plt.subplot(1, 2, 2)
    plt.imshow(generated_image_cpu.permute(1, 2, 0)); plt.title('Generated Photo'); plt.axis('off')
    plt.tight_layout()
    plt.savefig(comparison_save_path)
    plt.close()
    print(f"✅ Comparison figure saved to: {comparison_save_path}")

    return generated_image_cpu

# ========================================
# STEP 5: Main Execution Block (Adjusted for Your Paths)
# ========================================
if __name__ == '__main__':
    # --- Define I/O Paths ---
    # The input sketch path must be a *full* path to a file, including extension.
    # Assuming the input file is '22102A0036.jpg' and is located in the 'Sketchs' folder.
    
    # !! IMPORTANT: Append the file extension (e.g., .png, .jpg) to the input path !!
    INPUT_FILE_NAME = "23101A0059s.png" # <--- ADD THE FILE EXTENSION HERE
    
    # Use os.path.join to correctly construct the path for Windows
    FULL_INPUT_SKETCH_PATH = os.path.join(config.sketch_dir, INPUT_FILE_NAME)

    # Use the root directory for output (./) as requested
    OUTPUT_SAVE_DIR = "./"
    
    # 1. Initialize Generator
    generator = Generator().to(config.device)

    # 2. Load the Best Model Checkpoint
    model_checkpoint_path = os.path.join(config.checkpoint_dir, "checkpoint_epoch_batch_390.pth")
    
    try:
        checkpoint = torch.load(model_checkpoint_path, map_location=config.device)
        generator.load_state_dict(checkpoint['generator'])
        print(f"\n✓ SUCCESSFULLY LOADED Generator state from {model_checkpoint_path}")
        print("Model is ready for inference.")

        # 3. Run Inference
        generated_output = generate_from_sketch(
            generator, 
            full_sketch_path=FULL_INPUT_SKETCH_PATH, 
            save_dir=OUTPUT_SAVE_DIR
        )
        
        if generated_output is not None:
             print("\n🎉 Inference complete. Check the root directory for output files.")

    except FileNotFoundError:
        print(f"\n❌ FATAL ERROR: Checkpoint or Sketch file not found.")
        print(f"Ensure '{model_checkpoint_path}' (model) and '{FULL_INPUT_SKETCH_PATH}' (sketch) exist.")
    except Exception as e:
        print(f"\n❌ FATAL ERROR during model loading or inference: {e}")