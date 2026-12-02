import numpy as np
import matplotlib.pyplot as plt
from boid_simulation import Boid, WIDTH, HEIGHT, NUM_BOIDS, PERCEPTION_RADIUS, get_shortest_vector
from nn_swarm_controller import compute_nn_steering
from boid_simulation import compute_steering as compute_rule_steering

# Evaluation Parameters
EVAL_FRAMES = 2000
COLLISION_THRESHOLD = 5.0

def compute_metrics(boids):
    """Computes Alignment, Cohesion, and Collisions for a single frame."""
    alignments = []
    cohesions = []
    collisions = 0
    
    for boid in boids:
        local_vels = []
        local_positions = []
        
        for other in boids:
            if boid is not other:
                diff = get_shortest_vector(boid.position, other.position)
                dist = np.linalg.norm(diff)
                if dist < COLLISION_THRESHOLD:
                    collisions += 1
                if dist < PERCEPTION_RADIUS:
                    local_vels.append(other.velocity)
                    local_positions.append(other.position)
                    
        # Metric 1: Velocity Alignment (Average Cosine Similarity)
        if len(local_vels) > 0:
            avg_vel = np.mean(local_vels, axis=0)
            norm_boid = np.linalg.norm(boid.velocity)
            norm_avg = np.linalg.norm(avg_vel)
            if norm_boid > 0 and norm_avg > 0:
                cos_sim = np.dot(boid.velocity, avg_vel) / (norm_boid * norm_avg)
                alignments.append(cos_sim)
                
        # Metric 2: Cohesion (Average Distance to center of mass of neighbors)
        if len(local_positions) > 0:
            # Must compute center of mass using relative diffs for toroidal space
            center_diff = np.zeros(2)
            for pos in local_positions:
                center_diff += get_shortest_vector(pos, boid.position)
            center_diff /= len(local_positions)
            
            dist_to_center = np.linalg.norm(center_diff)
            cohesions.append(dist_to_center)
            
    avg_alignment = np.mean(alignments) if alignments else 0
    avg_cohesion = np.mean(cohesions) if cohesions else 0
    # Halve collisions since A->B and B->A are both counted
    return avg_alignment, avg_cohesion, collisions // 2 

def evaluate_controller(controller_func, name):
    print(f"Evaluating {name} for {EVAL_FRAMES} frames...")
    # Initialize fresh boids
    boids = [Boid(np.random.uniform(0, WIDTH), np.random.uniform(0, HEIGHT)) for _ in range(NUM_BOIDS)]
    
    metrics = {'alignment': [], 'cohesion': [], 'collisions': []}
    
    for frame in range(EVAL_FRAMES):
        if frame % 100 == 0:
            print(f"  Frame {frame}/{EVAL_FRAMES}")
            
        # Compute Next State
        controller_func(boids, noise_std=0.05) # Test under noisy conditions
        
        for boid in boids:
            boid.update()
            boid.edges()
            
        # Log Metrics
        align, coh, col = compute_metrics(boids)
        metrics['alignment'].append(align)
        metrics['cohesion'].append(coh)
        metrics['collisions'].append(col)
        
    return metrics

def plot_comparison(rule_metrics, nn_metrics):
    frames = range(EVAL_FRAMES)
    
    fig, axs = plt.subplots(3, 1, figsize=(10, 12))
    
    # 1. Alignment Plot
    axs[0].plot(frames, rule_metrics['alignment'], label='Rule-Based (Expert)', alpha=0.8, color='cyan')
    axs[0].plot(frames, nn_metrics['alignment'], label='NN (Imitation)', alpha=0.8, color='magenta')
    axs[0].set_title('Velocity Alignment (Heading Coherence)')
    axs[0].set_ylabel('Avg Cosine Similarity')
    axs[0].set_ylim(-1.0, 1.0)
    axs[0].legend()
    axs[0].grid(True)
    
    # 2. Cohesion Plot
    axs[1].plot(frames, rule_metrics['cohesion'], label='Rule-Based (Expert)', alpha=0.8, color='cyan')
    axs[1].plot(frames, nn_metrics['cohesion'], label='NN (Imitation)', alpha=0.8, color='magenta')
    axs[1].set_title('Swarm Cohesion (Distance to Local Center)')
    axs[1].set_ylabel('Pixels')
    axs[1].legend()
    axs[1].grid(True)
    
    # 3. Collision Plot (Cumulative)
    cumul_rule = np.cumsum(rule_metrics['collisions'])
    cumul_nn = np.cumsum(nn_metrics['collisions'])
    axs[2].plot(frames, cumul_rule, label='Rule-Based (Expert)', alpha=0.8, color='cyan')
    axs[2].plot(frames, cumul_nn, label='NN (Imitation)', alpha=0.8, color='magenta')
    axs[2].set_title('Cumulative Collisions (Separation Rule Failure)')
    axs[2].set_xlabel('Simulation Frames')
    axs[2].set_ylabel('Total Collisions')
    axs[2].legend()
    axs[2].grid(True)
    
    plt.tight_layout()
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    plt.savefig(os.path.join(base_dir, 'evaluation_comparison.png'))
    print(f"Saved comparison chart as {os.path.join(base_dir, 'evaluation_comparison.png')}")
    # plt.show() # Uncomment to view during interactive run

if __name__ == '__main__':
    # 1. Evaluate Truth Domain
    rule_results = evaluate_controller(compute_rule_steering, "Rule-Based Engine")
    
    # 2. Evaluate AI Domain
    nn_results = evaluate_controller(compute_nn_steering, "Neural Network Engine")
    
    # 3. Plot together
    plot_comparison(rule_results, nn_results)
