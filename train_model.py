import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
import numpy as np
import matplotlib.pyplot as plt
import os

# --- Model Parameters ---
INPUT_FEATURES = 20
HIDDEN_UNITS = 128
OUTPUT_FEATURES = 2
LEARNING_RATE = 0.001
EPOCHS = 100
BATCH_SIZE = 128

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'boid_dataset.csv')
MODEL_SAVE_PATH = os.path.join(BASE_DIR, 'boid_model.pth')
NORM_STATS_PATH = os.path.join(BASE_DIR, 'normalization_stats.npy')

class BoidNet(nn.Module):
    def __init__(self):
        super(BoidNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(INPUT_FEATURES, HIDDEN_UNITS),
            nn.BatchNorm1d(HIDDEN_UNITS),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS),
            nn.BatchNorm1d(HIDDEN_UNITS),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(HIDDEN_UNITS, HIDDEN_UNITS // 2),
            nn.BatchNorm1d(HIDDEN_UNITS // 2),
            nn.ReLU(),
            
            nn.Linear(HIDDEN_UNITS // 2, OUTPUT_FEATURES)
        )

    def forward(self, x):
        return self.network(x)

def load_and_preprocess_data():
    print(f"Loading data from {DATA_PATH}...")
    data = np.loadtxt(DATA_PATH, delimiter=",", skiprows=1) # skip the header row
    X = data[:, :INPUT_FEATURES]
    Y = data[:, INPUT_FEATURES:]
    
    # --- Feature Normalization ---
    # We normalize X to have mean=0 and std=1 (Z-Score Normalization)
    mean_x = np.mean(X, axis=0)
    # Add small epsilon to std to prevent division by zero
    std_x = np.std(X, axis=0) + 1e-8 
    
    print(f"Saving normalization stats to {NORM_STATS_PATH}")
    np.save(NORM_STATS_PATH, {'mean': mean_x, 'std': std_x})
    
    X_normalized = (X - mean_x) / std_x
    
    # Convert numpy arrays to PyTorch Tensors
    tensor_x = torch.Tensor(X_normalized)
    tensor_y = torch.Tensor(Y)
    
    # --- Compute Weights based on raw X ---
    weights = []
    alpha = 3.0
    epsilon = 1e-3
    for row in X:
        min_dist = float('inf')
        for i in range(5): # 5 neighbors
            dx = row[i*4]
            dy = row[i*4 + 1]
            dist = np.sqrt(dx**2 + dy**2)
            if dist > 1e-5 and dist < min_dist: # ignore padded ones
                min_dist = dist
        
        if min_dist == float('inf'): # if all padded
            min_dist = 1000.0 # Some large value
            
        w = 1 + alpha / (min_dist + epsilon)
        weights.append(w)
        
    tensor_w = torch.Tensor(weights)
    
    dataset = TensorDataset(tensor_x, tensor_y, tensor_w)
    
    # --- Data Splitting (80/10/10) ---
    total_size = len(dataset)
    train_size = int(0.8 * total_size)
    val_size = int(0.1 * total_size)
    test_size = total_size - train_size - val_size
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"Data Split: Train {train_size}, Val {val_size}, Test {test_size}")
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    return train_loader, val_loader, test_loader

def train_model():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found. Please run dataset_generator.py first.")
        return

    train_loader, val_loader, test_loader = load_and_preprocess_data()
    
    # Initialize Model, Loss, Optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    model = BoidNet().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    
    # Store history for plotting
    train_losses = []
    val_losses = []
    
    print("--- Starting Training Loop ---")
    for epoch in range(EPOCHS):
        # Training Phase
        model.train()
        running_loss = 0.0
        for batch_x, batch_y, batch_w in train_loader:
            batch_x, batch_y, batch_w = batch_x.to(device), batch_y.to(device), batch_w.to(device)
            
            # Forward pass
            outputs = model(batch_x)
            loss = torch.mean(batch_w.unsqueeze(1) * (outputs - batch_y)**2)
            
            # Backward and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * batch_x.size(0)
            
        epoch_train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(epoch_train_loss)
        
        # Validation Phase
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y, batch_w in val_loader:
                batch_x, batch_y, batch_w = batch_x.to(device), batch_y.to(device), batch_w.to(device)
                outputs = model(batch_x)
                loss = torch.mean(batch_w.unsqueeze(1) * (outputs - batch_y)**2)
                running_val_loss += loss.item() * batch_x.size(0)
                
        epoch_val_loss = running_val_loss / len(val_loader.dataset)
        val_losses.append(epoch_val_loss)
        
        # Step the learning rate scheduler based on validation loss
        scheduler.step(epoch_val_loss)
        
        if (epoch+1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Train Loss: {epoch_train_loss:.6f}, Val Loss: {epoch_val_loss:.6f}")
            
    # Test Phase
    model.eval()
    test_loss = 0.0
    with torch.no_grad():
         for batch_x, batch_y, batch_w in test_loader:
             batch_x, batch_y, batch_w = batch_x.to(device), batch_y.to(device), batch_w.to(device)
             outputs = model(batch_x)
             loss = torch.mean(batch_w.unsqueeze(1) * (outputs - batch_y)**2)
             test_loss += loss.item() * batch_x.size(0)
    print(f"Final Test Loss on unseen data: {test_loss / len(test_loader.dataset):.6f}")

    # Save Model Weights
    print(f"Saving model weights to {MODEL_SAVE_PATH}")
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    
    # Plot Training Curve
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, EPOCHS + 1), train_losses, label='Training Loss')
    plt.plot(range(1, EPOCHS + 1), val_losses, label='Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Mean Squared Error (MSE)')
    plt.title('Training and Validation Loss over Epochs')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(BASE_DIR, 'training_loss_curve.png'))
    print(f"Training curve saved as {os.path.join(BASE_DIR, 'training_loss_curve.png')}")
    # plt.show() # Uncomment to view during interactive run

if __name__ == '__main__':
    train_model()
