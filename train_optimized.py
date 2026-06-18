"""
Optimized Training Script for RTX 4060 8GB + i5-13490F + 32GB RAM
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoImageProcessor, AutoModelForDepthEstimation, Trainer, TrainingArguments
from PIL import Image
import numpy as np
import cv2
from pathlib import Path
from tqdm import tqdm
import glob
import os

# RTX 4060 Optimized Setup
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    # RTX 4060 optimizations
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    print("RTX 4060 optimizations enabled")

class OptimizedDataset(Dataset):
    def __init__(self, image_paths, processor):
        self.image_paths = image_paths
        self.processor = processor
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        try:
            # Load and resize image efficiently
            image = Image.open(img_path).convert("RGB")
            image = image.resize((518, 518), Image.LANCZOS)
            
            # Fast depth generation
            img_cv = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img_cv = cv2.resize(img_cv, (518, 518))
            
            # Enhanced depth simulation
            edges = cv2.Canny(img_cv, 50, 150)
            depth = cv2.GaussianBlur(edges, (15, 15), 0)
            
            # Add gradient for better depth
            h, w = depth.shape
            gradient = np.linspace(0, 1, h).reshape(-1, 1)
            depth = (depth.astype(np.float32) / 255.0) * 0.7 + gradient * 0.3
            
            # Process with model
            inputs = self.processor(images=image, return_tensors="pt")
            pixel_values = inputs["pixel_values"].squeeze(0)
            depth_tensor = torch.from_numpy(depth).float()
            
            return {
                "pixel_values": pixel_values,
                "labels": depth_tensor
            }
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return dummy data
            dummy_image = torch.zeros(3, 518, 518)
            dummy_depth = torch.zeros(518, 518)
            return {"pixel_values": dummy_image, "labels": dummy_depth}

def find_images():
    """Find all available images"""
    image_paths = []
    
    datasets_dir = Path("datasets")
    if datasets_dir.exists():
        # COCO images
        coco_dir = datasets_dir / "coco2017" / "val2017"
        if coco_dir.exists():
            coco_images = list(coco_dir.glob("*.jpg"))
            image_paths.extend([str(p) for p in coco_images])
        
        # Places365 images
        places_dir = datasets_dir / "places365" / "val_256"
        if places_dir.exists():
            places_images = list(places_dir.rglob("*.jpg"))
            image_paths.extend([str(p) for p in places_images])
    
    print(f"Found {len(image_paths)} images")
    
    # RTX 4060 can handle more images
    return image_paths[:10000]  # Use 10k images for better training

class OptimizedTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        
        predicted_depth = outputs.predicted_depth
        predicted_depth = nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=labels.shape[-2:],
            mode="bilinear",
            align_corners=False
        ).squeeze(1)
        
        # Combined loss for better training
        l1_loss = nn.L1Loss()(predicted_depth, labels)
        mse_loss = nn.MSELoss()(predicted_depth, labels)
        loss = l1_loss + 0.1 * mse_loss
        
        return (loss, outputs) if return_outputs else loss

def main():
    print("RTX 4060 + i5-13490F + 32GB RAM Optimized Training")
    print("=" * 60)
    
    # Find images
    image_paths = find_images()
    if len(image_paths) < 100:
        print("Not enough images! Run: python working_download.py")
        return
    
    # Load model
    model_name = "LiheYoung/depth-anything-small-hf"
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name)
    
    # Create dataset
    dataset = OptimizedDataset(image_paths, processor)
    
    # Split dataset (90% train, 10% val)
    train_size = int(0.9 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    print(f"Training: {train_size:,}, Validation: {val_size:,}")
    
    # RTX 4060 8GB Optimized Settings
    training_args = TrainingArguments(
        output_dir="./models/depth-anything-trained",
        num_train_epochs=5,                    # More epochs for better results
        per_device_train_batch_size=6,         # RTX 4060 can handle 6
        per_device_eval_batch_size=8,          # Higher for evaluation
        gradient_accumulation_steps=2,         # Effective batch = 12
        learning_rate=2e-5,                    # Optimal for fine-tuning
        weight_decay=0.01,
        warmup_steps=100,
        logging_steps=25,
        eval_strategy="steps",
        eval_steps=200,
        save_strategy="steps", 
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        remove_unused_columns=False,
        fp16=True,                             # Mixed precision for RTX 4060
        dataloader_num_workers=4,              # i5-13490F has good cores
        dataloader_pin_memory=True,            # 32GB RAM can handle this
        gradient_checkpointing=False,          # Disable for speed
        optim="adamw_torch",                   # Optimized optimizer
        lr_scheduler_type="cosine",            # Better learning rate schedule
        report_to=None,                        # Disable wandb/tensorboard
    )
    
    # Create trainer
    trainer = OptimizedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
    )
    
    print("\nStarting optimized training...")
    print("Expected time: 45-60 minutes")
    print("Monitor GPU usage: nvidia-smi")
    
    # Train
    trainer.train()
    
    # Save model
    output_dir = "./models/depth-anything-trained"
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    
    print(f"\nTraining complete! Model saved to: {output_dir}")
    print("Performance optimized for RTX 4060!")
    print("Run: python app.py")

if __name__ == "__main__":
    main()