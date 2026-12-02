import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Simulation Parameters ---
WIDTH, HEIGHT = 800, 600
NUM_BOIDS = 60
MAX_SPEED = 4.0
MIN_SPEED = 2.0
MAX_FORCE = 0.1
PERCEPTION_RADIUS = 40.0

# Weights for the rules
W_SEP = 2.0
W_ALI = 0.55
W_COH = 1.2

# Configurable Noise Parameter (Standard Deviation for Gaussian Noise)
NOISE_STD = 0.06

def compute_density(boids, width, height, bins=30):
    """Computes a 2D density heatmap of boid positions."""
    x_positions = [boid.position[0] for boid in boids]
    y_positions = [boid.position[1] for boid in boids]
    heatmap, xedges, yedges = np.histogram2d(
        x_positions, y_positions, 
        bins=bins, 
        range=[[0, width], [0, height]]
    )
    return heatmap

def plot_density(heatmap):
    """Visualizes the single density heatmap."""
    plt.figure(figsize=(8, 6))
    plt.imshow(heatmap.T, cmap='coolwarm', origin='lower', interpolation='nearest')
    plt.colorbar(label='Boid Density')
    plt.title('Number Density Heatmap')
    plt.show()

class Boid:
    def __init__(self, x, y):
        self.position = np.array([x, y], dtype=float)
        # Initialize with random velocity
        angle = np.random.uniform(0, 2 * np.pi)
        self.velocity = np.array([np.cos(angle), np.sin(angle)]) * MAX_SPEED
        self.acceleration = np.zeros(2)

    def update(self):
        # Update velocity with acceleration (steering forces)
        self.velocity += self.acceleration
        
        # Limit speed
        speed = np.linalg.norm(self.velocity)
        if speed > MAX_SPEED:
            self.velocity = (self.velocity / speed) * MAX_SPEED
        elif speed < MIN_SPEED and speed > 0:
            self.velocity = (self.velocity / speed) * MIN_SPEED
            
        # Update position
        self.position += self.velocity
        
        # Reset acceleration for the next frame
        self.acceleration = np.zeros(2)

    def apply_force(self, force):
        self.acceleration += force

    def edges(self):
        # Wrap-around boundaries
        self.position[0] %= WIDTH
        self.position[1] %= HEIGHT

def limit_vector(v, max_mag):
    mag = np.linalg.norm(v)
    if mag > max_mag:
        return (v / mag) * max_mag
    return v

def get_shortest_vector(p1, p2):
    dx = p1[0] - p2[0]
    dy = p1[1] - p2[1]
    
    if dx > WIDTH / 2: dx -= WIDTH
    elif dx < -WIDTH / 2: dx += WIDTH
    if dy > HEIGHT / 2: dy -= HEIGHT
    elif dy < -HEIGHT / 2: dy += HEIGHT
        
    return np.array([dx, dy])

def separation(boid, boids):
    steering = np.zeros(2)
    total = 0
    for other in boids:
        if other is not boid:
            diff = get_shortest_vector(boid.position, other.position)
            d = np.linalg.norm(diff)
            if 0 < d < PERCEPTION_RADIUS / 1.5: # Increased separation detection range
                steering += diff / (d**2 + 1e-5)
                total += 1
    if total > 0:
        steering /= total
        if np.linalg.norm(steering) > 0:
            steering = (steering / np.linalg.norm(steering)) * MAX_SPEED
            steering -= boid.velocity
            steering = limit_vector(steering, MAX_FORCE)
    return steering

def alignment(boid, boids):
    steering = np.zeros(2)
    total = 0
    for other in boids:
        if other is not boid:
            diff = get_shortest_vector(boid.position, other.position)
            d = np.linalg.norm(diff)
            if 0 < d < PERCEPTION_RADIUS:
                steering += other.velocity
                total += 1
    if total > 0:
        steering /= total
        if np.linalg.norm(steering) > 0:
            steering = (steering / np.linalg.norm(steering)) * MAX_SPEED
            steering -= boid.velocity
            steering = limit_vector(steering, MAX_FORCE)
    return steering

def cohesion(boid, boids):
    steering = np.zeros(2)
    total = 0
    center_of_mass = np.zeros(2)
    for other in boids:
        if other is not boid:
            diff = get_shortest_vector(boid.position, other.position)
            d = np.linalg.norm(diff)
            if 0 < d < PERCEPTION_RADIUS:
                center_of_mass -= diff # Use relative position for toroidal wrap
                total += 1
    if total > 0:
        center_of_mass /= total
        desired = center_of_mass
        if np.linalg.norm(desired) > 0:
            desired = (desired / np.linalg.norm(desired)) * MAX_SPEED
            steering = desired - boid.velocity
            steering = limit_vector(steering, MAX_FORCE)
    return steering

def compute_steering(boids, noise_std=NOISE_STD):
    # Calculate forces before applying them to avoid order-dependent behavior
    accelerations = []
    for boid in boids:
        sep = separation(boid, boids)
        ali = alignment(boid, boids)
        coh = cohesion(boid, boids)
        
        # Combine forces
        steering = (sep * W_SEP) + (ali * W_ALI) + (coh * W_COH)
        
        # Add Stochastic Perturbations (Gaussian Noise)
        if noise_std > 0:
            noise = np.random.normal(0, noise_std, 2)
            steering += noise
            
        # Fix: We don't cap the final combined steering to the baseline MAX_FORCE.
        # Imposing the base limit here squashes the separation priority (W_SEP = 2.8)!
        # Instead, we just give it enough headroom for the weighted forces combined.
        steering = limit_vector(steering, MAX_FORCE * (W_SEP + W_ALI + W_COH))
        accelerations.append(steering)
        
    for i, boid in enumerate(boids):
        boid.apply_force(accelerations[i])

def main():
    boids = [Boid(np.random.uniform(0, WIDTH), np.random.uniform(0, HEIGHT)) for _ in range(NUM_BOIDS)]
    
    fig, ax1 = plt.subplots(1, 1, figsize=(8, 6))
    
    ax1.set_xlim(0, WIDTH)
    ax1.set_ylim(0, HEIGHT)
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.set_title("Rule-Based Boid Swarm Simulation (with Noise)")
    ax1.set_facecolor('black')
    

    
    # Using quiver to draw boids as arrows to see their heading
    X = [b.position[0] for b in boids]
    Y = [b.position[1] for b in boids]
    U = [b.velocity[0] for b in boids]
    V = [b.velocity[1] for b in boids]
    quiver = ax1.quiver(X, Y, U, V, color='cyan', width=0.005, pivot='mid',
                       headwidth=4, headlength=6, headaxislength=5)

    # Initialize a cumulative heatmap to track where boids spend the most time
    cumulative_heatmap = np.zeros((30, 30))

    def update_plot(frame):
        compute_steering(boids, NOISE_STD)
        X, Y, U, V = [], [], [], []
        for boid in boids:
            boid.update()
            boid.edges()
            
            x, y = boid.position[0], boid.position[1]
            X.append(x)
            Y.append(y)
            U.append(boid.velocity[0])
            V.append(boid.velocity[1])
            
        # Add current timestep's density to the cumulative tracking
        current_heatmap = compute_density(boids, WIDTH, HEIGHT, bins=30)
        cumulative_heatmap[:, :] += current_heatmap
            
        quiver.set_offsets(np.c_[X, Y])
        quiver.set_UVC(U, V)
        
        return quiver,

    ani = animation.FuncAnimation(fig, update_plot, frames=2000, interval=30, blit=True)
    plt.show()

    # After the animation window is closed, display the cumulative density heatmap
    plot_density(cumulative_heatmap)

if __name__ == "__main__":
    main()
