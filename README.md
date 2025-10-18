# Brain MRI Anomaly Detection with Vision Transformers

## Project Structure

```
.
└── root/
    ├── train_logs/
    ├── Models/
    │   └── Train_001/
    │       ├── Model.pth
    │       ├── best_model.pth
    │       ├── params.txt
    │       └── Results/
    │           ├── Confusion_matrix.png
    │           ├── Train_history.png
    │           └── Anomaly_visualizations.png
    ├── Data/
    │   ├── train/
    │   ├── val/
    │   └── test/
    ├── Scripts/
    │   ├── Augmenter.py
    │   ├── DataLoader.py
    │   ├── Model.py
    │   ├── Losses.py
    │   ├── Train.py
    │   ├── Test.py
    │   └── Validation.py
    ├── .gitignore
    ├── requirements.txt
    ├── README.md
    └── LICENSE
```

## File Descriptions

### **Scripts/**

**`Model.py`** - Core architecture components

- `VectorQuantizer`: Discrete latent space quantization
- `Encoder3D`: 3D convolutional encoder for MRI compression
- `Decoder3D`: 3D transpose convolution decoder
- `VoxelTransformer`: Autoregressive Transformer for voxel prediction
- `AnomalyDetector`: Complete end-to-end model

**`DataLoader.py`** - Data loading and preprocessing

- `MRIDataset`: PyTorch Dataset class for loading brain MRIs
- `MRIDataLoader`: Custom DataLoader with prefetching
- Normalization, resampling, cropping utilities
- Train/val/test split management

**`Augmenter.py`** - Data augmentation pipeline

- `MRIAugmenter`: Self-supervised augmentation for normal scans
- Random rotation, flip, elastic deformation
- Intensity perturbation (contrast, brightness)
- Gaussian noise, blur
- Output: augmented normal scans for robust feature learning

**`Losses.py`** - Custom loss functions

- `ReconstructionLoss`: MSE/MAE for autoencoder
- `VQLoss`: Vector quantization commitment loss
- `PerplexityLoss`: Codebook coverage metric
- `CombinedLoss`: Weighted sum for training

**`Train.py`** - Training pipeline

- Epoch loop with gradient updates
- Model checkpointing (best model + periodic saves)
- Validation during training
- Learning rate scheduling
- Logging to train_logs/

**`Validation.py`** - Validation on held-out normal data

- Reconstruction error computation
- Anomaly score distribution on normal scans
- Early stopping criteria
- Metrics tracking (loss, perplexity, codebook usage)

**`Test.py`** - Evaluation on pathological scans

- Generate per-voxel anomaly scores
- Lesion detection metrics (AUROC, Dice, sensitivity/specificity)
- Visualization of detected regions
- Comparison with ground truth labels
- Results saved to Models/Train_XXX/Results/

### **Data/**

```
Data/
├── train/
│   ├── normal_scans_001.nii.gz
│   ├── normal_scans_002.nii.gz
│   └── ...
├── val/
│   ├── normal_val_001.nii.gz
│   └── ...
└── test/
    ├── pathology_001.nii.gz  (with labels)
    ├── pathology_001_mask.nii.gz
    └── ...
```

### **Models/Train_XXX/**

- **`Model.pth`**: Latest checkpoint (for resuming training)
- **`best_model.pth`**: Best validation performance weights
- **`params.txt`**: Hyperparameters log

  ```
  vocab_size: 512
  latent_dim: 64
  d_model: 256
  nhead: 8
  num_layers: 6
  batch_size: 4
  learning_rate: 0.001
  epochs: 100
  ```

### **Models/Train_XXX/Results/**

- **`Train_history.png`**: Loss curves (reconstruction, VQ, total)
- **`Confusion_matrix.png`**: Detection metrics heatmap
- **`Anomaly_visualizations.png`**: Overlaid anomaly maps on test MRIs

### **Root Files**

**`.gitignore`**

```
Data/
Models/*/
train_logs/
*.pth
*.nii.gz
__pycache__/
*.pyc
.DS_Store
*.log
```

**`requirements.txt`**

```
torch>=2.0.0
torchvision>=0.15.0
numpy>=1.23.0
nibabel>=5.0.0
scipy>=1.10.0
scikit-image>=0.21.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
einops>=0.6.1
tqdm>=4.65.0
tensorboard>=2.13.0
```

**`README.md`** - Project documentation

- Overview of approach
- Installation instructions
- Usage examples
- Dataset preparation guide
- Results and benchmarks

**`LICENSE`** - MIT or Apache 2.0

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Prepare data (download + preprocess)
python Scripts/DataLoader.py --prepare

# Train model
python Scripts/Train.py --config params.txt --output-dir Models/Train_001

# Validate
python Scripts/Validation.py --model Models/Train_001/best_model.pth --data Data/val

# Test on pathological scans
python Scripts/Test.py --model Models/Train_001/best_model.pth --data Data/test --output Models/Train_001/Results
```

---

## Training Workflow

1. **Initialize** → Create `Models/Train_XXX/` directory with hyperparameters
2. **Pre-train** → Run `Train.py` on normal brain MRIs (self-supervised)
3. **Monitor** → Watch validation metrics in `train_logs/`
4. **Checkpoint** → Best model saved as `best_model.pth`
5. **Evaluate** → Run `Test.py` on labeled pathology datasets
6. **Visualize** → Generate anomaly maps in `Results/`
