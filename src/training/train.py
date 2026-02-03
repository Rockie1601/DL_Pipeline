import os
import argparse
import yaml
import logging
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, roc_auc_score

from src.data.dataset import DICOMDataset, generate_mock_dataset
from src.models.model_3d import Simple3DCNN

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train(config_path):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    # 1. Setup Data
    data_dir = config['data']['data_dir']
    
    # Check if data exists, if not generate mock
    if not os.path.exists(data_dir) or not os.listdir(data_dir):
        logger.info("Data directory empty or missing. Generating MOCK dataset...")
        generate_mock_dataset(data_dir, num_studies=20, num_slices=32)
    
    # Transforms
    train_transform = {
        'augment': True, 
        'target_shape': tuple(config['data']['input_shape'])
    }
    val_transform = {
        'augment': False,
        'target_shape': tuple(config['data']['input_shape'])
    }
    
    train_dataset = DICOMDataset(
        data_dir, 
        mode='train', 
        val_split=config['data']['val_split'],
        transform=train_transform
    )
    val_dataset = DICOMDataset(
        data_dir, 
        mode='val', 
        val_split=config['data']['val_split'],
        transform=val_transform
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=True, 
        num_workers=config['data']['num_workers']
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config['data']['batch_size'], 
        shuffle=False, 
        num_workers=config['data']['num_workers']
    )
    
    logger.info(f"Training on {len(train_dataset)} samples, Validating on {len(val_dataset)} samples.")

    # 2. Setup Model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Simple3DCNN()
    model.to(device)
    
    # 3. Setup Training
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['training']['learning_rate'])
    
    best_val_loss = float('inf')
    save_dir = config['training']['save_dir']
    os.makedirs(save_dir, exist_ok=True)
    
    # 4. Loop
    epochs = config['training']['epochs']
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        all_preds = []
        all_labels = []
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs).squeeze(1)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
            probs = torch.sigmoid(outputs).detach().cpu().numpy()
            all_preds.extend(probs)
            all_labels.extend(labels.detach().cpu().numpy())
            
        train_loss /= len(train_dataset)
        train_acc = accuracy_score([1 if p > 0.5 else 0 for p in all_preds], all_labels)
        
        # Validation
        model.eval()
        val_loss = 0.0
        val_preds = []
        val_labels = []
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs).squeeze(1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                
                probs = torch.sigmoid(outputs).detach().cpu().numpy()
                val_preds.extend(probs)
                val_labels.extend(labels.detach().cpu().numpy())
                
        val_loss /= len(val_dataset)
        val_acc = accuracy_score([1 if p > 0.5 else 0 for p in val_preds], val_labels)
        
        logger.info(f"Epoch {epoch+1}/{epochs}: Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        # Save Checkpoint
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            ckpt_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"Saved best model to {ckpt_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/train_config.yaml")
    args = parser.parse_args()
    
    train(args.config)
