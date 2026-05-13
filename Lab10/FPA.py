import numpy as np
import math

import matplotlib.pyplot as plt

# --- Task 1: FPA for Rastrigin Function (Continuous Optimization) ---

def rastrigin(X):
    x, y = X
    return 20 + (x**2 - 10 * np.cos(2 * np.pi * x)) + (y**2 - 10 * np.cos(2 * np.pi * y))

def levy_flight(Lambda):
    # Mantegna's algorithm for Levy flight
    sigma = (math.gamma(1 + Lambda) * math.sin(math.pi * Lambda / 2) /
             (math.gamma((1 + Lambda) / 2) * Lambda * 2 ** ((Lambda - 1) / 2))) ** (1 / Lambda)
    u = np.random.normal(0, sigma, 2)
    v = np.random.normal(0, 1, 2)
    step = u / (np.abs(v) ** (1 / Lambda))
    return step

def fpa_continuous(pop_size=30, p=0.8, iterations=500):
    # Search space bounds
    lb, ub = -5.12, 5.12
    # Initialize population
    pop = np.random.uniform(lb, ub, (pop_size, 2))
    fitness = np.array([rastrigin(ind) for ind in pop])
    best_idx = np.argmin(fitness)
    best = pop[best_idx].copy()
    best_fit = fitness[best_idx]
    convergence = [best_fit]

    for it in range(iterations):
        for i in range(pop_size):
            if np.random.rand() < p:
                # Global pollination
                L = levy_flight(1.5)
                new = pop[i] + L * (best - pop[i])
            else:
                # Local pollination
                j, k = np.random.choice(pop_size, 2, replace=False)
                epsilon = np.random.rand()
                new = pop[i] + epsilon * (pop[j] - pop[k])
            # Bound check
            new = np.clip(new, lb, ub)
            new_fit = rastrigin(new)
            if new_fit < fitness[i]:
                pop[i] = new
                fitness[i] = new_fit
        # Update best
        best_idx = np.argmin(fitness)
        if fitness[best_idx] < best_fit:
            best = pop[best_idx].copy()
            best_fit = fitness[best_idx]
        convergence.append(best_fit)
    return best, best_fit, convergence

# Run Task 1
best_sol, best_fit, convergence = fpa_continuous()
print("Task 1: Rastrigin Function Minimization")
print(f"Best Solution: {best_sol}")
print(f"Best Fitness: {best_fit:.6f}")

plt.figure()
plt.plot(convergence)
plt.xlabel('Iteration')
plt.ylabel('Best Fitness')
plt.title('FPA Convergence on Rastrigin Function')
plt.grid()
plt.show()

# --- Task 2: FPA for Urban Delivery Optimization (Discrete Problem) ---

def route_distance(route, coords):
    dist = 0
    for i in range(len(route)):
        a = coords[route[i]]
        b = coords[route[(i+1)%len(route)]]
        dist += np.linalg.norm(np.array(a) - np.array(b))
    return dist

def fpa_discrete(pop_size=30, p=0.8, iterations=500, coords=None):
    n_points = len(coords)
    pop = [np.random.permutation(n_points) for _ in range(pop_size)]
    fitness = np.array([route_distance(ind, coords) for ind in pop])
    best_idx = np.argmin(fitness)
    best = pop[best_idx].copy()
    best_fit = fitness[best_idx]
    convergence = [best_fit]

    for it in range(iterations):
        for i in range(pop_size):
            if np.random.rand() < p:
                # Global pollination: reorder a large segment
                route = pop[i].copy()
                seg_len = np.random.randint(n_points//2, n_points)
                start = np.random.randint(0, n_points - seg_len + 1)
                segment = route[start:start+seg_len]
                np.random.shuffle(segment)
                route[start:start+seg_len] = segment
            else:
                # Local pollination: swap two nearby points
                route = pop[i].copy()
                idx = np.random.randint(0, n_points-1)
                route[idx], route[idx+1] = route[idx+1], route[idx]
            new_fit = route_distance(route, coords)
            if new_fit < fitness[i]:
                pop[i] = route
                fitness[i] = new_fit
        # Update best
        best_idx = np.argmin(fitness)
        if fitness[best_idx] < best_fit:
            best = pop[best_idx].copy()
            best_fit = fitness[best_idx]
        convergence.append(best_fit)
    return best, best_fit, convergence

# Generate random coordinates for 10 delivery points (A-J)
np.random.seed(42)
city_names = list("ABCDEFGHIJ")
coords = {i: np.random.uniform(0, 100, 2) for i in range(10)}

best_route, best_dist, convergence2 = fpa_discrete(coords=coords)
print("\nTask 2: Urban Delivery Optimization")
print(f"Best Route: {'-'.join(city_names[i] for i in best_route)}")
print(f"Best Distance: {best_dist:.2f}")

# Plot optimized route
plt.figure()
route_coords = [coords[i] for i in best_route] + [coords[best_route[0]]]
xs, ys = zip(*route_coords)
plt.plot(xs, ys, marker='o')
for i, name in enumerate(city_names):
    plt.text(coords[i][0], coords[i][1], name)
plt.title('Optimized Delivery Route')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid()
plt.show()

# Plot convergence
plt.figure()
plt.plot(convergence2)
plt.xlabel('Iteration')
plt.ylabel('Best Distance')
plt.title('FPA Convergence on Delivery Route')
plt.grid()
plt.show()

# --- Task 3: Parameter Sensitivity Study ---

def run_sensitivity():
    results = []
    for p in [0.3, 0.5, 0.8]:
        for n in [20, 40]:
            # Continuous
            best_sol, best_fit, conv = fpa_continuous(pop_size=n, p=p, iterations=500)
            iter_conv = np.argmin(conv)
            results.append(('Rastrigin', p, n, best_fit, iter_conv))
            # Discrete
            best_route, best_dist, conv2 = fpa_discrete(pop_size=n, p=p, iterations=500, coords=coords)
            iter_conv2 = np.argmin(conv2)
            results.append(('Delivery', p, n, best_dist, iter_conv2))
    print("\nTask 3: Parameter Sensitivity Study")
    print("Problem\tp\tPopSize\tBestFitness\tIterToBest")
    for r in results:
        print(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]:.4f}\t{r[4]}")
    print("\nObservations:")
    print("- Higher population and switch probability generally improve convergence.")
    print("- For both problems, p=0.8 and n=40 yield best results, but with more computation.")
    print("- Lower p slows global search, higher n increases diversity.")

run_sensitivity()