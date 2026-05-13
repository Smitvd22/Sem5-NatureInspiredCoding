import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist, squareform
import random
from typing import List, Tuple, Dict, Any
import time

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

class OptimizationFunctions:
    """Benchmark optimization functions"""
    
    @staticmethod
    def sphere(x):
        """Sphere function: f(x) = sum(x_i^2)"""
        return np.sum(x**2)
    
    @staticmethod
    def rastrigin(x):
        """Rastrigin function"""
        n = len(x)
        return 10*n + np.sum(x**2 - 10*np.cos(2*np.pi*x))
    
    @staticmethod
    def ackley(x):
        """Ackley function"""
        n = len(x)
        term1 = -20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n))
        term2 = -np.exp(np.sum(np.cos(2*np.pi*x)) / n)
        return term1 + term2 + 20 + np.e
    
    @staticmethod
    def schaffer_n1(x):
        """Schaffer N.1 multi-objective function"""
        f1 = x**2
        f2 = (x - 2)**2
        return np.array([f1, f2])
    
    @staticmethod
    def zdt1(x):
        """ZDT1 multi-objective function"""
        f1 = x[0]
        g = 1 + 9 * np.sum(x[1:]) / (len(x) - 1)
        f2 = g * (1 - np.sqrt(x[0] / g))
        return np.array([f1, f2])

class RandomWalk:
    """Random Walk optimization algorithms"""
    
    def __init__(self, func, bounds, dimension=30):
        self.func = func
        self.bounds = bounds
        self.dimension = dimension
        
    def standard_random_walk(self, max_iter=10000, step_size=0.1):
        """Standard Random Walk with fixed step size"""
        # Initialize random solution
        x = np.random.uniform(self.bounds[0], self.bounds[1], self.dimension)
        best_x = x.copy()
        best_fitness = self.func(x)
        
        fitness_history = [best_fitness]
        
        for iteration in range(max_iter):
            # Generate random step
            step = np.random.normal(0, step_size, self.dimension)
            x_new = x + step
            
            # Clip to bounds
            x_new = np.clip(x_new, self.bounds[0], self.bounds[1])
            
            # Evaluate new solution
            fitness_new = self.func(x_new)
            
            # Accept if better (greedy)
            if fitness_new < best_fitness:
                best_x = x_new.copy()
                best_fitness = fitness_new
                x = x_new
            else:
                # Random restart occasionally
                if np.random.random() < 0.01:
                    x = np.random.uniform(self.bounds[0], self.bounds[1], self.dimension)
            
            fitness_history.append(best_fitness)
            
        return best_x, best_fitness, fitness_history
    
    def adaptive_random_walk(self, max_iter=10000, initial_step=1.0, decay_rate=0.999):
        """Adaptive Random Walk with decreasing step size"""
        # Initialize random solution
        x = np.random.uniform(self.bounds[0], self.bounds[1], self.dimension)
        best_x = x.copy()
        best_fitness = self.func(x)
        
        fitness_history = [best_fitness]
        step_size = initial_step
        
        for iteration in range(max_iter):
            # Adaptive step size
            step_size *= decay_rate
            
            # Generate random step
            step = np.random.normal(0, step_size, self.dimension)
            x_new = x + step
            
            # Clip to bounds
            x_new = np.clip(x_new, self.bounds[0], self.bounds[1])
            
            # Evaluate new solution
            fitness_new = self.func(x_new)
            
            # Accept if better
            if fitness_new < best_fitness:
                best_x = x_new.copy()
                best_fitness = fitness_new
                x = x_new
                # Increase step size slightly when improving
                step_size *= 1.1
            else:
                # Random restart occasionally
                if np.random.random() < 0.01:
                    x = np.random.uniform(self.bounds[0], self.bounds[1], self.dimension)
                    step_size = initial_step * 0.5
            
            fitness_history.append(best_fitness)
            
        return best_x, best_fitness, fitness_history

class SimulatedAnnealing:
    """Simulated Annealing for comparison"""
    
    def __init__(self, func, bounds, dimension=30):
        self.func = func
        self.bounds = bounds
        self.dimension = dimension
        
    def optimize(self, max_iter=10000, initial_temp=100, cooling_rate=0.99):
        """Simulated Annealing optimization"""
        # Initialize
        x = np.random.uniform(self.bounds[0], self.bounds[1], self.dimension)
        best_x = x.copy()
        best_fitness = self.func(x)
        current_fitness = best_fitness
        
        fitness_history = [best_fitness]
        temperature = initial_temp
        
        for iteration in range(max_iter):
            # Generate neighbor
            step = np.random.normal(0, 0.1, self.dimension)
            x_new = x + step
            x_new = np.clip(x_new, self.bounds[0], self.bounds[1])
            
            fitness_new = self.func(x_new)
            
            # Accept or reject
            if fitness_new < current_fitness or \
               np.random.random() < np.exp(-(fitness_new - current_fitness) / temperature):
                x = x_new
                current_fitness = fitness_new
                
                if fitness_new < best_fitness:
                    best_x = x_new.copy()
                    best_fitness = fitness_new
            
            # Cool down
            temperature *= cooling_rate
            fitness_history.append(best_fitness)
            
        return best_x, best_fitness, fitness_history

class MultiObjectiveOptimizer:
    """Multi-objective optimization with Pareto dominance"""
    
    def __init__(self, func, bounds):
        self.func = func
        self.bounds = bounds
        
    def dominates(self, sol1, sol2):
        """Check if sol1 dominates sol2"""
        return np.all(sol1 <= sol2) and np.any(sol1 < sol2)
    
    def update_archive(self, archive, new_solution, new_objectives):
        """Update Pareto archive"""
        # Remove dominated solutions
        archive = [(sol, obj) for sol, obj in archive 
                  if not self.dominates(new_objectives, obj)]
        
        # Add new solution if not dominated
        dominated = False
        for _, obj in archive:
            if self.dominates(obj, new_objectives):
                dominated = True
                break
                
        if not dominated:
            archive.append((new_solution, new_objectives))
            
        return archive
    
    def multi_objective_random_walk(self, max_iter=5000):
        """Multi-objective Random Walk"""
        archive = []
        
        for iteration in range(max_iter):
            # Generate random solution
            if isinstance(self.bounds, list) and len(self.bounds) == 2 and isinstance(self.bounds[0], (int, float)):
                # Scalar bounds case (e.g., [-10, 10])
                x = np.random.uniform(self.bounds[0], self.bounds[1])
            elif isinstance(self.bounds, tuple) and len(self.bounds) == 2 and isinstance(self.bounds[0], (int, float)):
                # Scalar bounds case (e.g., (-10, 10))
                x = np.random.uniform(self.bounds[0], self.bounds[1])
            else:
                # Vector bounds case (e.g., [[-5, -5], [5, 5]])
                x = np.random.uniform(self.bounds[0], self.bounds[1], len(self.bounds[0]))
            
            # Evaluate objectives
            objectives = self.func(x)
            
            # Update archive
            archive = self.update_archive(archive, x, objectives)
            
        return archive

class AntColonyOptimization:
    """Ant Colony Optimization for TSP"""
    
    def __init__(self, distance_matrix):
        self.distance_matrix = np.array(distance_matrix)
        self.n_cities = len(distance_matrix)
        self.pheromone = None
        self.heuristic = None
        
    def initialize_pheromone_heuristic(self, tau0=0.1):
        """Initialize pheromone trails and heuristic information"""
        self.pheromone = np.full((self.n_cities, self.n_cities), tau0)
        # Avoid division by zero
        self.heuristic = 1.0 / (self.distance_matrix + 1e-10)
        np.fill_diagonal(self.heuristic, 0)
        
    def construct_tour(self, alpha=1.0, beta=2.0):
        """Construct a tour for one ant"""
        tour = [0]  # Start from city 0
        unvisited = set(range(1, self.n_cities))
        
        current_city = 0
        
        while unvisited:
            # Calculate probabilities
            probabilities = []
            for city in unvisited:
                prob = (self.pheromone[current_city, city] ** alpha) * \
                       (self.heuristic[current_city, city] ** beta)
                probabilities.append(prob)
            
            # Normalize probabilities
            probabilities = np.array(probabilities)
            probabilities /= probabilities.sum()
            
            # Select next city
            next_city_idx = np.random.choice(len(probabilities), p=probabilities)
            next_city = list(unvisited)[next_city_idx]
            
            tour.append(next_city)
            unvisited.remove(next_city)
            current_city = next_city
            
        return tour
    
    def calculate_tour_length(self, tour):
        """Calculate total tour length"""
        length = 0
        for i in range(len(tour)):
            length += self.distance_matrix[tour[i], tour[(i + 1) % len(tour)]]
        return length
    
    def update_pheromone(self, tours, tour_lengths, rho=0.1, Q=100):
        """Update pheromone trails"""
        # Evaporation
        self.pheromone *= (1 - rho)
        
        # Deposition
        for tour, length in zip(tours, tour_lengths):
            delta_tau = Q / length
            for i in range(len(tour)):
                city_from = tour[i]
                city_to = tour[(i + 1) % len(tour)]
                self.pheromone[city_from, city_to] += delta_tau
                self.pheromone[city_to, city_from] += delta_tau  # Symmetric
    
    def optimize(self, n_ants=None, n_iterations=100, alpha=1.0, beta=2.0, rho=0.1):
        """Main ACO optimization loop"""
        if n_ants is None:
            n_ants = self.n_cities
            
        self.initialize_pheromone_heuristic()
        
        best_tour = None
        best_length = float('inf')
        convergence = []
        
        for iteration in range(n_iterations):
            tours = []
            tour_lengths = []
            
            # Construct tours for all ants
            for ant in range(n_ants):
                tour = self.construct_tour(alpha, beta)
                length = self.calculate_tour_length(tour)
                tours.append(tour)
                tour_lengths.append(length)
                
                # Update best solution
                if length < best_length:
                    best_length = length
                    best_tour = tour.copy()
            
            # Update pheromone
            self.update_pheromone(tours, tour_lengths, rho)
            
            convergence.append(best_length)
            
        return best_tour, best_length, convergence

def greedy_tsp(distance_matrix, start_city=0):
    """Greedy nearest neighbor TSP solver"""
    n_cities = len(distance_matrix)
    tour = [start_city]
    unvisited = set(range(n_cities)) - {start_city}
    current_city = start_city
    
    while unvisited:
        nearest_city = min(unvisited, key=lambda city: distance_matrix[current_city, city])
        tour.append(nearest_city)
        unvisited.remove(nearest_city)
        current_city = nearest_city
    
    # Calculate tour length
    tour_length = sum(distance_matrix[tour[i], tour[(i+1) % len(tour)]] 
                     for i in range(len(tour)))
    
    return tour, tour_length

def run_single_objective_experiments():
    """Run single-objective optimization experiments"""
    print("=" * 60)
    print("SINGLE-OBJECTIVE OPTIMIZATION EXPERIMENTS")
    print("=" * 60)
    
    functions = {
        'Sphere': (OptimizationFunctions.sphere, [-5.12, 5.12]),
        'Rastrigin': (OptimizationFunctions.rastrigin, [-5.12, 5.12]),
        'Ackley': (OptimizationFunctions.ackley, [-5, 5])
    }
    
    results = {}
    
    for func_name, (func, bounds) in functions.items():
        print(f"\nTesting {func_name} Function:")
        
        # Random Walk Standard
        rw = RandomWalk(func, bounds, dimension=30)
        best_x_std, best_f_std, hist_std = rw.standard_random_walk()
        
        # Random Walk Adaptive
        best_x_adp, best_f_adp, hist_adp = rw.adaptive_random_walk()
        
        # Simulated Annealing
        sa = SimulatedAnnealing(func, bounds, dimension=30)
        best_x_sa, best_f_sa, hist_sa = sa.optimize()
        
        results[func_name] = {
            'RW_Standard': best_f_std,
            'RW_Adaptive': best_f_adp,
            'SA': best_f_sa,
            'histories': {
                'RW_Standard': hist_std,
                'RW_Adaptive': hist_adp,
                'SA': hist_sa
            }
        }
        
        print(f"  Standard RW: {best_f_std:.6f}")
        print(f"  Adaptive RW: {best_f_adp:.6f}")
        print(f"  Simulated Annealing: {best_f_sa:.6f}")
    
    # Plot convergence curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    for i, (func_name, result) in enumerate(results.items()):
        ax = axes[i]
        histories = result['histories']
        
        ax.semilogy(histories['RW_Standard'], label='Standard RW', alpha=0.8)
        ax.semilogy(histories['RW_Adaptive'], label='Adaptive RW', alpha=0.8)
        ax.semilogy(histories['SA'], label='Simulated Annealing', alpha=0.8)
        
        ax.set_title(f'{func_name} Function')
        ax.set_xlabel('Iterations')
        ax.set_ylabel('Best Fitness (log scale)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('single_objective_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return results

def run_multi_objective_experiments():
    """Run multi-objective optimization experiments"""
    print("\n" + "=" * 60)
    print("MULTI-OBJECTIVE OPTIMIZATION EXPERIMENTS")
    print("=" * 60)
    
    # Schaffer N.1
    print("\nTesting Schaffer N.1:")
    mo_opt = MultiObjectiveOptimizer(OptimizationFunctions.schaffer_n1, [-10, 10])
    archive = mo_opt.multi_objective_random_walk(max_iter=10000)
    
    print(f"Found {len(archive)} non-dominated solutions")
    
    # Plot Pareto front
    plt.figure(figsize=(10, 6))
    
    if archive:
        objectives = np.array([obj for _, obj in archive])
        plt.subplot(1, 2, 1)
        plt.scatter(objectives[:, 0], objectives[:, 1], alpha=0.7)
        plt.xlabel('f1(x) = x²')
        plt.ylabel('f2(x) = (x-2)²')
        plt.title('Schaffer N.1 Pareto Front')
        plt.grid(True, alpha=0.3)
        
        # True Pareto front for comparison
        x_true = np.linspace(0, 2, 100)
        f1_true = x_true**2
        f2_true = (x_true - 2)**2
        plt.plot(f1_true, f2_true, 'r-', label='True Pareto Front', linewidth=2)
        plt.legend()
    
    # ZDT1 (optional) - needs 30 dimensions
    print("\nTesting ZDT1 (optional):")
    mo_opt_zdt = MultiObjectiveOptimizer(OptimizationFunctions.zdt1, [0, 1])
    archive_zdt = []
    
    # Generate solutions for ZDT1 (30-dimensional)
    for _ in range(10000):
        x = np.random.uniform(0, 1, 30)  # 30-dimensional solution for ZDT1
        objectives = OptimizationFunctions.zdt1(x)
        archive_zdt = mo_opt_zdt.update_archive(archive_zdt, x, objectives)
    
    print(f"Found {len(archive_zdt)} non-dominated solutions")
    
    if archive_zdt:
        objectives_zdt = np.array([obj for _, obj in archive_zdt])
        plt.subplot(1, 2, 2)
        plt.scatter(objectives_zdt[:, 0], objectives_zdt[:, 1], alpha=0.7)
        plt.xlabel('f1')
        plt.ylabel('f2')
        plt.title('ZDT1 Pareto Front')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('multi_objective_pareto.png', dpi=300, bbox_inches='tight')
    plt.show()

def run_tsp_experiments():
    """Run TSP experiments with ACO"""
    print("\n" + "=" * 60)
    print("TRAVELING SALESMAN PROBLEM - ANT COLONY OPTIMIZATION")
    print("=" * 60)
    
    # 15-city symmetric distance matrix (example)
    np.random.seed(42)
    cities = np.random.rand(15, 2) * 100  # Random city coordinates
    distance_matrix = squareform(pdist(cities))
    
    print(f"Problem size: {len(distance_matrix)} cities")
    
    # Greedy baseline
    greedy_tour, greedy_length = greedy_tsp(distance_matrix)
    print(f"\nGreedy baseline tour length: {greedy_length:.2f}")
    
    # Random tour baseline
    random_lengths = []
    for _ in range(20):
        random_tour = list(range(len(distance_matrix)))
        random.shuffle(random_tour[1:])  # Keep starting city fixed
        random_length = sum(distance_matrix[random_tour[i], random_tour[(i+1) % len(random_tour)]] 
                          for i in range(len(random_tour)))
        random_lengths.append(random_length)
    
    print(f"Random tour - Best: {min(random_lengths):.2f}, Average: {np.mean(random_lengths):.2f}")
    
    # ACO optimization
    print("\nRunning ACO optimization...")
    aco = AntColonyOptimization(distance_matrix)
    
    # Parameter study
    parameter_combinations = [
        {'alpha': 1.0, 'beta': 2.0, 'rho': 0.1},
        {'alpha': 1.0, 'beta': 5.0, 'rho': 0.1},
        {'alpha': 2.0, 'beta': 2.0, 'rho': 0.1},
        {'alpha': 1.0, 'beta': 2.0, 'rho': 0.3},
    ]
    
    aco_results = []
    
    for params in parameter_combinations:
        run_results = []
        for run in range(5):
            best_tour, best_length, convergence = aco.optimize(
                n_iterations=100, 
                alpha=params['alpha'],
                beta=params['beta'],
                rho=params['rho']
            )
            run_results.append(best_length)
        
        aco_results.append({
            'params': params,
            'mean': np.mean(run_results),
            'std': np.std(run_results),
            'best': min(run_results)
        })
        
        print(f"α={params['alpha']}, β={params['beta']}, ρ={params['rho']}: "
              f"{np.mean(run_results):.2f} ± {np.std(run_results):.2f}")
    
    # Best ACO run for visualization
    best_params = parameter_combinations[0]
    best_tour, best_length, convergence = aco.optimize(
        n_iterations=100,
        alpha=best_params['alpha'],
        beta=best_params['beta'],
        rho=best_params['rho']
    )
    
    improvement = ((greedy_length - best_length) / greedy_length) * 100
    print(f"\nBest ACO tour length: {best_length:.2f}")
    print(f"Improvement over greedy: {improvement:.1f}%")
    
    # Plot results
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Convergence plot
    ax1.plot(convergence)
    ax1.axhline(y=greedy_length, color='r', linestyle='--', label='Greedy baseline')
    ax1.set_xlabel('Iterations')
    ax1.set_ylabel('Best Tour Length')
    ax1.set_title('ACO Convergence')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Tour visualization
    tour_cities = cities[best_tour + [best_tour[0]]]  # Close the tour
    ax2.plot(tour_cities[:, 0], tour_cities[:, 1], 'o-', markersize=8, linewidth=2)
    ax2.scatter(cities[:, 0], cities[:, 1], c='red', s=100, zorder=5)
    
    # Add city numbers
    for i, (x, y) in enumerate(cities):
        ax2.annotate(str(i), (x, y), xytext=(5, 5), textcoords='offset points')
    
    ax2.set_xlabel('X coordinate')
    ax2.set_ylabel('Y coordinate')
    ax2.set_title(f'Best ACO Tour (Length: {best_length:.2f})')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('tsp_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return aco_results

def print_summary_table(single_obj_results, aco_results):
    """Print summary table of all results"""
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    
    print("\nSingle-Objective Optimization Results:")
    print("-" * 50)
    print(f"{'Function':<12} {'Standard RW':<15} {'Adaptive RW':<15} {'Simulated Annealing':<20}")
    print("-" * 50)
    
    for func_name, results in single_obj_results.items():
        print(f"{func_name:<12} {results['RW_Standard']:<15.2e} "
              f"{results['RW_Adaptive']:<15.2e} {results['SA']:<20.2e}")
    
    print("\nACO TSP Results:")
    print("-" * 60)
    print(f"{'Parameters':<25} {'Best':<10} {'Mean ± Std':<15}")
    print("-" * 60)
    
    for result in aco_results:
        params = result['params']
        param_str = f"α={params['alpha']}, β={params['beta']}, ρ={params['rho']}"
        print(f"{param_str:<25} {result['best']:<10.2f} "
              f"{result['mean']:.2f} ± {result['std']:.2f}")

def main():
    """Main execution function"""
    print("Nature-Inspired Computing Optimization Suite")
    print("Practicals 3 & 4: Random Walk and Ant Colony Optimization")
    
    start_time = time.time()
    
    # Run experiments
    single_obj_results = run_single_objective_experiments()
    run_multi_objective_experiments()
    aco_results = run_tsp_experiments()
    
    # Print summary
    print_summary_table(single_obj_results, aco_results)
    
    end_time = time.time()
    print(f"\nTotal execution time: {end_time - start_time:.2f} seconds")
    
    print("\nAll experiments completed successfully!")
    print("Generated plots:")
    print("- single_objective_convergence.png")
    print("- multi_objective_pareto.png") 
    print("- tsp_results.png")

if __name__ == "__main__":
    main()
