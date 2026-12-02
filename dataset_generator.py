import numpy as np
import os
from boid_simulation import Boid, get_shortest_vector, limit_vector, separation, alignment, cohesion, WIDTH, HEIGHT, NUM_BOIDS, MAX_SPEED, MAX_FORCE, PERCEPTION_RADIUS, W_SEP, W_ALI, W_COH, NOISE_STD

# --- Dataset Generation Parameters ---
K_NEIGHBORS = 5
TIMESTEPS = 2000
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_FILE = os.path.join(BASE_DIR, 'boid_dataset.csv')

def get_k_nearest_neighbors_features(boid, boids, k=K_NEIGHBORS):
    """
    Finds the K nearest neighbors within PERCEPTION_RADIUS.
    Constructs a 20-dimensional feature vector based on relative states.
    Pads with zeros if fewer than K neighbors are found.
    """
    neighbors = []
    
    for other in boids:
        if other is not boid:
            diff = get_shortest_vector(other.position, boid.position)
            dist = np.linalg.norm(diff)
            if dist < PERCEPTION_RADIUS:
                neighbors.append((dist, other))
                
    # Sort by distance
    neighbors.sort(key=lambda x: x[0])
    
    # Take top K
    closest_k = neighbors[:k]
    
    features = []
    for dist, neighbor in closest_k:
        # Calculate relative states using toroidal shortest distance
        rel_pos = get_shortest_vector(neighbor.position, boid.position)
        rel_vel = neighbor.velocity - boid.velocity
            
        features.extend([rel_pos[0], rel_pos[1], rel_vel[0], rel_vel[1]])
        
    # Zero padding if fewer than K neighbors
    num_missing = k - len(closest_k)
    if num_missing > 0:
        features.extend([0.0] * (num_missing * 4))
        
    return np.array(features, dtype=np.float32)

def generate_dataset():
    print(f"Initializing simulation with {NUM_BOIDS} boids for dataset generation...")
    boids = [Boid(np.random.uniform(0, WIDTH), np.random.uniform(0, HEIGHT)) for _ in range(NUM_BOIDS)]
    
    dataset_inputs = []
    dataset_targets = []
    
    print(f"Running simulation for {TIMESTEPS} timesteps...")
    
    for t in range(TIMESTEPS):
        if t % 100 == 0:
            print(f"Processing timestep {t}/{TIMESTEPS}...")
            
        # 1. First Pass: Compute everything
        accelerations = []
        frame_inputs = []
        
        for boid in boids:
            # Find min_dist for oversampling
            min_dist = float('inf')
            for other in boids:
                if other is not boid:
                    dist = np.linalg.norm(get_shortest_vector(other.position, boid.position))
                    if dist < min_dist:
                        min_dist = dist
            
            # Determine copies based on min_dist
            if min_dist < 15.0:
                copies = 3
            elif min_dist < 25.0:
                copies = 2
            else:
                copies = 1

            # Get Features (Inputs for NN)
            features = get_k_nearest_neighbors_features(boid, boids, K_NEIGHBORS)
            frame_inputs.extend([features] * copies)
            
            # Compute Rules (Targets for NN)
            sep = separation(boid, boids)
            ali = alignment(boid, boids)
            coh = cohesion(boid, boids)
            
            steering = (sep * W_SEP) + (ali * W_ALI) + (coh * W_COH)
            
            # Add stochastic perturbation during data generation so NN learns Robustly
            if NOISE_STD > 0:
                 noise = np.random.normal(0, NOISE_STD, 2)
                 steering += noise
                 
            # Fix: Apply the same max force sum logic here as we did in the main simulation
            target_steering = limit_vector(steering, MAX_FORCE * (W_SEP + W_ALI + W_COH))
            accelerations.append(target_steering)
            dataset_targets.extend([target_steering] * copies)
            
        # Store Data
        dataset_inputs.extend(frame_inputs)
            
        # 2. Second Pass: Apply motion
        for i, boid in enumerate(boids):
            boid.apply_force(accelerations[i])
            boid.update()
            boid.edges()
            
    X = np.array(dataset_inputs, dtype=np.float32)
    Y = np.array(dataset_targets, dtype=np.float32)
    
    print(f"Dataset generated! Shape X: {X.shape}, Shape Y: {Y.shape}")
    
    # Save as .csv instead of npz
    output_path = OUTPUT_FILE
    combined_data = np.hstack((X, Y))
    header = ",".join([f"f_{i}" for i in range(X.shape[1])] + ["target_x", "target_y"])
    np.savetxt(output_path, combined_data, delimiter=",", header=header, comments="")
    print(f"Dataset successfully saved to {output_path}")

if __name__ == '__main__':
    generate_dataset()
