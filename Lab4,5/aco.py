import numpy as np
import random

import matplotlib.pyplot as plt

# Fixed random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

# 15-city symmetric distance matrix (example, replace with actual data if provided)
distance_matrix = np.array([
    [0, 2, 9, 10, 7, 3, 8, 5, 6, 4, 7, 8, 9, 6, 5],
    [2, 0, 6, 4, 3, 5, 7, 8, 9, 6, 5, 4, 3, 2, 7],
    [9, 6, 0, 8, 5, 7, 3, 4, 2, 6, 8, 9, 7, 5, 4],
    [10, 4, 8, 0, 6, 9, 5, 3, 7, 8, 6, 5, 4, 7, 8],
    [7, 3, 5, 6, 0, 4, 8, 9, 5, 3, 2, 6, 7, 8, 9],
    [3, 5, 7, 9, 4, 0, 6, 8, 7, 5, 4, 3, 2, 7, 6],
    [8, 7, 3, 5, 8, 6, 0, 4, 2, 5, 7, 8, 6, 4, 3],
    [5, 8, 4, 3, 9, 8, 4, 0, 6, 7, 5, 4, 3, 2, 7],
    [6, 9, 2, 7, 5, 7, 2, 6, 0, 4, 8, 9, 7, 5, 4],
    [4, 6, 6, 8, 3, 5, 5, 7, 4, 0, 2, 6, 7, 8, 9],
    [7, 5, 8, 6, 2, 4, 7, 5, 8, 2, 0, 4, 3, 2, 7],
    [8, 4, 9, 5, 6, 3, 8, 4, 9, 6, 4, 0, 2, 7, 6],
    [9, 3, 7, 4, 7, 2, 6, 3, 7, 7, 3, 2, 0, 4, 5],
    [6, 2, 5, 7, 8, 7, 4, 2, 5, 8, 2, 7, 4, 0, 3],
    [5, 7, 4, 8, 9, 6, 3, 7, 4, 9, 7, 6, 5, 3, 0]
])

n_cities = distance_matrix.shape[0]

def tour_length(tour, dist_matrix):
    return sum(dist_matrix[tour[i], tour[(i+1)%len(tour)]] for i in range(len(tour)))

def greedy_tour(dist_matrix):
    start = random.randint(0, n_cities-1)
    unvisited = set(range(n_cities))
    tour = [start]
    unvisited.remove(start)
    while unvisited:
        last = tour[-1]
        next_city = min(unvisited, key=lambda x: dist_matrix[last, x])
        tour.append(next_city)
        unvisited.remove(next_city)
    return tour

def random_tour(dist_matrix):
    tour = list(range(n_cities))
    random.shuffle(tour)
    return tour

def run_random_baseline(dist_matrix, runs=20):
    lengths = []
    for _ in range(runs):
        tour = random_tour(dist_matrix)
        lengths.append(tour_length(tour, dist_matrix))
    return min(lengths), np.mean(lengths), np.std(lengths)

class AntColony:
    def __init__(self, dist_matrix, alpha=1, beta=2, rho=0.5, Q=100, n_ants=None, n_iter=100):
        self.dist_matrix = dist_matrix
        self.n = dist_matrix.shape[0]
        self.alpha = alpha
        self.beta = beta
        self.rho = rho
        self.Q = Q
        self.n_ants = n_ants if n_ants else self.n
        self.n_iter = n_iter
        self.eta = 1 / (dist_matrix + np.eye(self.n))  # Avoid division by zero
        self.eta[dist_matrix == 0] = 0
        self.tau0 = 1.0
        self.tau = np.ones((self.n, self.n)) * self.tau0

    def _probabilities(self, current, unvisited):
        tau = self.tau[current, list(unvisited)]
        eta = self.eta[current, list(unvisited)]
        numerators = (tau ** self.alpha) * (eta ** self.beta)
        denom = np.sum(numerators)
        return numerators / denom if denom > 0 else np.ones_like(numerators) / len(numerators)

    def construct_solutions(self):
        tours = []
        for ant in range(self.n_ants):
            start = random.randint(0, self.n-1)
            tour = [start]
            unvisited = set(range(self.n))
            unvisited.remove(start)
            while unvisited:
                probs = self._probabilities(tour[-1], unvisited)
                next_city = random.choices(list(unvisited), weights=probs)[0]
                tour.append(next_city)
                unvisited.remove(next_city)
            tours.append(tour)
        return tours

    def update_pheromones(self, tours, lengths):
        self.tau *= (1 - self.rho)
        for tour, length in zip(tours, lengths):
            for i in range(self.n):
                a, b = tour[i], tour[(i+1)%self.n]
                self.tau[a, b] += self.Q / length
                self.tau[b, a] += self.Q / length  # symmetric

    def run(self):
        best_tour = None
        best_length = float('inf')
        convergence = []
        for it in range(self.n_iter):
            tours = self.construct_solutions()
            lengths = [tour_length(t, self.dist_matrix) for t in tours]
            min_idx = np.argmin(lengths)
            if lengths[min_idx] < best_length:
                best_length = lengths[min_idx]
                best_tour = tours[min_idx]
            self.update_pheromones(tours, lengths)
            convergence.append(best_length)
        return best_tour, best_length, convergence

# --- Main execution ---
if __name__ == "__main__":
    # Baselines
    greedy = greedy_tour(distance_matrix)
    greedy_len = tour_length(greedy, distance_matrix)
    rand_best, rand_mean, rand_std = run_random_baseline(distance_matrix)

    # ACO parameters
    alpha, beta, rho = 1, 2, 0.5
    aco = AntColony(distance_matrix, alpha=alpha, beta=beta, rho=rho, n_iter=100)
    best_tour, best_length, convergence = aco.run()

    # Results
    print(f"Greedy tour length: {greedy_len}")
    print(f"Random baseline: best={rand_best}, mean={rand_mean:.2f}, std={rand_std:.2f}")
    print(f"ACO best tour length: {best_length}")

    # Plot convergence
    plt.plot(convergence)
    plt.xlabel("Iteration")
    plt.ylabel("Best-so-far Tour Length")
    plt.title("ACO Convergence Curve")
    plt.show()

    # Plot best tour
    plt.figure()
    coords = np.array([[np.cos(2*np.pi*i/n_cities), np.sin(2*np.pi*i/n_cities)] for i in range(n_cities)])
    tour_coords = coords[best_tour + [best_tour[0]]]
    plt.plot(tour_coords[:,0], tour_coords[:,1], marker='o')
    plt.title("ACO Best Tour (city positions are for visualization only)")
    plt.show()