import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import torch
import os

from boid_simulation import Boid, WIDTH, HEIGHT, NUM_BOIDS, MAX_SPEED, MAX_FORCE, NOISE_STD, separation, W_SEP, W_ALI, W_COH, get_shortest_vector
from dataset_generator import get_k_nearest_neighbors_features
from train_model import BoidNet, MODEL_SAVE_PATH, NORM_STATS_PATH

# --- Setup Neural Controller ---
device = torch.device('cpu') 
model = BoidNet()

try:
    if not os.path.exists(MODEL_SAVE_PATH) or not os.path.exists(NORM_STATS_PATH):
        raise FileNotFoundError(f"Missing {MODEL_SAVE_PATH} or {NORM_STATS_PATH}. Train the model first.")
        
    print(f"Loading trained weights from: {MODEL_SAVE_PATH}")
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=device))
    model.eval() # Set to inference mode
    
    print(f"Loading normalization statistics from: {NORM_STATS_PATH}")
    norm_stats = np.load(NORM_STATS_PATH, allow_pickle=True).item()
    mean_features = norm_stats['mean']
    std_features = norm_stats['std']
    
except Exception as e:
    print(f"Init Error: {e}")
    exit()

def get_neural_steering(boid, boids):
    """
    Looks at local state, normalizes features, passes through NN, 
    and receives AI-determined x and y steering forces.
    """
    # 1. Retrieve raw 20-dim features using the exact same function as generator
    raw_features = get_k_nearest_neighbors_features(boid, boids)
    
    # 2. Normalize heavily to match Training Distribution
    normalized_features = (raw_features - mean_features) / std_features
    
    # 3. Convert to Pytorch tensor and predict
    tensor_input = torch.Tensor(normalized_features).unsqueeze(0).to(device) # Shape: (1, 20)
    
    with torch.no_grad():
        predicted_steering = model(tensor_input).numpy().squeeze() # Shape: (2,)
        
    return predicted_steering

def compute_nn_steering(boids, noise_std=NOISE_STD):
    accelerations = []
    
    # Pass 1: Query Neural Network uniformly for all boids
    for boid in boids:
        nn_steering = get_neural_steering(boid, boids)
        
        # --- Hybrid Safety Control ---
        SAFETY_THRESHOLD = 10.0
        BETA_MAX = 0.4
        
        min_dist = float('inf')
        for other in boids:
            if other is not boid:
                dist = np.linalg.norm(get_shortest_vector(other.position, boid.position))
                if dist < min_dist:
                    min_dist = dist
        
        if min_dist < SAFETY_THRESHOLD:
            weight = (SAFETY_THRESHOLD - min_dist) / SAFETY_THRESHOLD
            beta = BETA_MAX * weight
            sep_force = separation(boid, boids)
            nn_steering += beta * sep_force * W_SEP
            
        # Test structural integrity under stochastic perturbations
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, 2)
            nn_steering += noise
            
        # Fix: the NN learned to output vectors scaled up to MAX_FORCE * (W_SEP+W_ALI+W_COH)
        # We must limit it by the SAME maximum magnitude or it will act sluggish/erratic.
        nn_magnitude = np.linalg.norm(nn_steering)
        combined_max_force = MAX_FORCE * (W_SEP + W_ALI + W_COH)
        if nn_magnitude > combined_max_force:
            nn_steering = (nn_steering / nn_magnitude) * combined_max_force
            
        accelerations.append(nn_steering)
        
    # Pass 2: Apply physical acceleration vectors
    for i, boid in enumerate(boids):
        boid.apply_force(accelerations[i])

def main():
    boids = [Boid(np.random.uniform(0, WIDTH), np.random.uniform(0, HEIGHT)) for _ in range(NUM_BOIDS)]
    
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
    
    ax1.set_xlim(0, WIDTH)
    ax1.set_ylim(0, HEIGHT)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("Neural Network Controlled Swarm Simulation (with Noise)")
    ax1.set_facecolor('#111111') # Slightly different dark background to distinguish from baseline
    

    
    # Use quiver to draw NN-controlled boids as arrows to see their heading
    X = [b.position[0] for b in boids]
    Y = [b.position[1] for b in boids]
    U = [b.velocity[0] for b in boids]
    V = [b.velocity[1] for b in boids]
    quiver = ax1.quiver(X, Y, U, V, color='magenta', width=0.005, pivot='mid',
                       headwidth=4, headlength=6, headaxislength=5)

    def update_plot(frame):
        compute_nn_steering(boids, NOISE_STD)
        X, Y, U, V = [], [], [], []
        for boid in boids:
            boid.update()
            boid.edges()
            
            x, y = boid.position[0], boid.position[1]
            X.append(x)
            Y.append(y)
            U.append(boid.velocity[0])
            V.append(boid.velocity[1])
            

            
        quiver.set_offsets(np.c_[X, Y])
        quiver.set_UVC(U, V)
        
        return quiver,

    ani = animation.FuncAnimation(fig, update_plot, frames=2000, interval=30, blit=True)
    plt.show()

if __name__ == "__main__":
    main()
