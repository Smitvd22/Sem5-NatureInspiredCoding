import numpy as np
from scipy.special import gamma
import time
from mpl_toolkits.mplot3d import Axes3D

import matplotlib.pyplot as plt

class CSA:
    def __init__(self, n_nests=25, dimensions=2, max_iterations=1000, 
                 pa=0.25, alpha=0.01, lambda_param=1.5, bounds=(-5, 5)):
        self.n_nests = n_nests
        self.dimensions = dimensions
        self.max_iterations = max_iterations
        self.pa = pa  # Discovery rate
        self.alpha = alpha  # Step size
        self.lambda_param = lambda_param
        self.bounds = bounds
        self.best_nest = None
        self.best_fitness = float('inf')
        self.fitness_history = []
        
    def levy_flight(self):
        """Generate Lévy flight step"""
        # Calculate sigma for Lévy distribution
        num = gamma(1 + self.lambda_param) * np.sin(np.pi * self.lambda_param / 2)
        den = gamma((1 + self.lambda_param) / 2) * self.lambda_param * (2 ** ((self.lambda_param - 1) / 2))
        sigma = (num / den) ** (1 / self.lambda_param)
        
        u = np.random.normal(0, sigma, self.dimensions)
        v = np.random.normal(0, 1, self.dimensions)
        step = u / (np.abs(v) ** (1 / self.lambda_param))
        
        return step
    
    def get_cuckoo(self, nest):
        """Get cuckoo via Lévy flights"""
        step_size = self.alpha * self.levy_flight()
        new_nest = nest + step_size * np.random.randn(self.dimensions)
        
        # Apply bounds
        new_nest = np.clip(new_nest, self.bounds[0], self.bounds[1])
        return new_nest
    
    def abandon_worst_nests(self, nests, fitness_values):
        """Abandon worst nests with probability pa"""
        n_abandon = int(self.pa * self.n_nests)
        # Sort indices by fitness (worst first)
        sorted_indices = np.argsort(fitness_values)[::-1]
        
        for i in range(n_abandon):
            idx = sorted_indices[i]
            # Replace with random nest
            nests[idx] = np.random.uniform(self.bounds[0], self.bounds[1], self.dimensions)
        
        return nests
    
    def optimize(self, objective_function):
        """Main optimization loop"""
        # Initialize nests
        nests = np.random.uniform(self.bounds[0], self.bounds[1], (self.n_nests, self.dimensions))
        fitness_values = np.array([objective_function(nest) for nest in nests])
        
        # Find initial best
        best_idx = np.argmin(fitness_values)
        self.best_nest = nests[best_idx].copy()
        self.best_fitness = fitness_values[best_idx]
        self.fitness_history = [self.best_fitness]
        
        for iteration in range(self.max_iterations):
            # Generate new solutions via Lévy flights
            for i in range(self.n_nests):
                # Get cuckoo via Lévy flight
                new_nest = self.get_cuckoo(nests[i])
                new_fitness = objective_function(new_nest)
                
                # Choose random nest j
                j = np.random.randint(0, self.n_nests)
                
                # Replace if better
                if new_fitness < fitness_values[j]:
                    nests[j] = new_nest
                    fitness_values[j] = new_fitness
            
            # Abandon worst nests
            nests = self.abandon_worst_nests(nests, fitness_values)
            fitness_values = np.array([objective_function(nest) for nest in nests])
            
            # Update best solution
            best_idx = np.argmin(fitness_values)
            if fitness_values[best_idx] < self.best_fitness:
                self.best_nest = nests[best_idx].copy()
                self.best_fitness = fitness_values[best_idx]
            
            self.fitness_history.append(self.best_fitness)
        
        return self.best_nest, self.best_fitness

class PSO:
    def __init__(self, n_particles=25, dimensions=2, max_iterations=1000,
                 w=0.7, c1=1.5, c2=1.5, bounds=(-5, 5)):
        self.n_particles = n_particles
        self.dimensions = dimensions
        self.max_iterations = max_iterations
        self.w = w  # Inertia weight
        self.c1 = c1  # Cognitive coefficient
        self.c2 = c2  # Social coefficient
        self.bounds = bounds
        self.best_position = None
        self.best_fitness = float('inf')
        self.fitness_history = []
    
    def optimize(self, objective_function):
        """Main optimization loop"""
        # Initialize particles
        positions = np.random.uniform(self.bounds[0], self.bounds[1], 
                                    (self.n_particles, self.dimensions))
        velocities = np.zeros((self.n_particles, self.dimensions))
        
        # Initialize personal bests
        personal_bests = positions.copy()
        personal_best_fitness = np.array([objective_function(p) for p in positions])
        
        # Initialize global best
        best_idx = np.argmin(personal_best_fitness)
        self.best_position = personal_bests[best_idx].copy()
        self.best_fitness = personal_best_fitness[best_idx]
        self.fitness_history = [self.best_fitness]
        
        for iteration in range(self.max_iterations):
            for i in range(self.n_particles):
                # Update velocity
                r1, r2 = np.random.random(self.dimensions), np.random.random(self.dimensions)
                velocities[i] = (self.w * velocities[i] + 
                               self.c1 * r1 * (personal_bests[i] - positions[i]) +
                               self.c2 * r2 * (self.best_position - positions[i]))
                
                # Update position
                positions[i] += velocities[i]
                positions[i] = np.clip(positions[i], self.bounds[0], self.bounds[1])
                
                # Evaluate fitness
                fitness = objective_function(positions[i])
                
                # Update personal best
                if fitness < personal_best_fitness[i]:
                    personal_bests[i] = positions[i].copy()
                    personal_best_fitness[i] = fitness
                    
                    # Update global best
                    if fitness < self.best_fitness:
                        self.best_position = positions[i].copy()
                        self.best_fitness = fitness
            
            self.fitness_history.append(self.best_fitness)
        
        return self.best_position, self.best_fitness

# Benchmark Functions
def rastrigin(x):
    """Rastrigin function"""
    n = len(x)
    return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def ackley(x):
    """Ackley function"""
    n = len(x)
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(2 * np.pi * x))
    return -20 * np.exp(-0.2 * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + 20 + np.e

def schwefel(x):
    """Schwefel function"""
    n = len(x)
    return 418.9829 * n - np.sum(x * np.sin(np.sqrt(np.abs(x))))

# Task A - Core CSA Implementation
def task_a():
    """Core CSA Implementation"""
    functions = {'Rastrigin': rastrigin, 'Ackley': ackley, 'Schwefel': schwefel}
    dimensions = [2, 30]
    
    results = {}
    
    for func_name, func in functions.items():
        results[func_name] = {}
        print(f"\nOptimizing {func_name} function:")
        
        for dim in dimensions:
            print(f"  Dimensions: {dim}")
            
            # Set appropriate bounds for each function
            if func_name == 'Schwefel':
                bounds = (-500, 500)
            else:
                bounds = (-5, 5)
            
            csa = CSA(dimensions=dim, bounds=bounds, max_iterations=1000)
            start_time = time.time()
            best_solution, best_fitness = csa.optimize(func)
            end_time = time.time()
            
            results[func_name][dim] = {
                'best_solution': best_solution,
                'best_fitness': best_fitness,
                'time': end_time - start_time,
                'fitness_history': csa.fitness_history
            }
            
            print(f"    Best fitness: {best_fitness:.6f}")
            print(f"    Time: {end_time - start_time:.3f} seconds")
    
    return results

# Task B - Parameter Sensitivity Analysis
def task_b():
    """Parameter Sensitivity Analysis"""
    alpha_values = [0.01, 0.1, 0.5, 1.0]
    pa_values = [0.1, 0.25, 0.5]
    
    results = {}
    
    print("\nParameter Sensitivity Analysis:")
    
    # Test different alpha values
    print("Testing different alpha values:")
    results['alpha'] = {}
    for alpha in alpha_values:
        csa = CSA(dimensions=2, alpha=alpha, max_iterations=500)
        _, best_fitness = csa.optimize(rastrigin)
        results['alpha'][alpha] = {
            'best_fitness': best_fitness,
            'fitness_history': csa.fitness_history
        }
        print(f"  α = {alpha}: Best fitness = {best_fitness:.6f}")
    
    # Test different pa values
    print("Testing different pa values:")
    results['pa'] = {}
    for pa in pa_values:
        csa = CSA(dimensions=2, pa=pa, max_iterations=500)
        _, best_fitness = csa.optimize(rastrigin)
        results['pa'][pa] = {
            'best_fitness': best_fitness,
            'fitness_history': csa.fitness_history
        }
        print(f"  pa = {pa}: Best fitness = {best_fitness:.6f}")
    
    return results

# Task C - Comparison with PSO
def task_c():
    """Comparison with PSO"""
    functions = {'Rastrigin': rastrigin, 'Ackley': ackley, 'Schwefel': schwefel}
    dimensions = [2, 30]
    
    results = {}
    
    print("\nCSA vs PSO Comparison:")
    
    for func_name, func in functions.items():
        results[func_name] = {}
        print(f"\n{func_name} function:")
        
        for dim in dimensions:
            print(f"  Dimensions: {dim}")
            
            if func_name == 'Schwefel':
                bounds = (-500, 500)
            else:
                bounds = (-5, 5)
            
            # CSA
            csa = CSA(dimensions=dim, bounds=bounds, max_iterations=1000)
            start_time = time.time()
            csa_best_solution, csa_best_fitness = csa.optimize(func)
            csa_time = time.time() - start_time
            
            # PSO
            pso = PSO(dimensions=dim, bounds=bounds, max_iterations=1000)
            start_time = time.time()
            pso_best_solution, pso_best_fitness = pso.optimize(func)
            pso_time = time.time() - start_time
            
            results[func_name][dim] = {
                'CSA': {
                    'best_fitness': csa_best_fitness,
                    'time': csa_time,
                    'fitness_history': csa.fitness_history
                },
                'PSO': {
                    'best_fitness': pso_best_fitness,
                    'time': pso_time,
                    'fitness_history': pso.fitness_history
                }
            }
            
            print(f"    CSA: {csa_best_fitness:.6f} (Time: {csa_time:.3f}s)")
            print(f"    PSO: {pso_best_fitness:.6f} (Time: {pso_time:.3f}s)")
    
    return results

# Task D - Visualization
def visualize_results(csa_results, pso_results):
    """Create visualizations"""
    # 2D Rastrigin visualization
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # helper to get PSO fitness history with fallback
    def _get_pso_history(results, func, dim):
        # Primary structure used by task_c: results[func][dim]['PSO']['fitness_history']
        try:
            return results[func][dim]['PSO']['fitness_history']
        except Exception:
            # Fallback: if results already have flat fitness_history like csa_results
            try:
                return results[func][dim]['fitness_history']
            except Exception:
                return []
    
    # Convergence curves for 2D problems
    axes[0, 0].plot(csa_results['Rastrigin'][2]['fitness_history'], label='CSA', linewidth=2)
    axes[0, 0].plot(_get_pso_history(pso_results, 'Rastrigin', 2), label='PSO', linewidth=2)
    axes[0, 0].set_xlabel('Iterations')
    axes[0, 0].set_ylabel('Best Fitness')
    axes[0, 0].set_title('2D Rastrigin - Convergence Comparison')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    axes[0, 0].set_yscale('log')
    
    # Convergence curves for 30D problems
    axes[0, 1].plot(csa_results['Rastrigin'][30]['fitness_history'], label='CSA', linewidth=2)
    axes[0, 1].plot(_get_pso_history(pso_results, 'Rastrigin', 30), label='PSO', linewidth=2)
    axes[0, 1].set_xlabel('Iterations')
    axes[0, 1].set_ylabel('Best Fitness')
    axes[0, 1].set_title('30D Rastrigin - Convergence Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True)
    axes[0, 1].set_yscale('log')
    
    # Parameter sensitivity plots
    param_results = task_b()
    
    # Alpha sensitivity
    alpha_vals = list(param_results['alpha'].keys())
    alpha_fitness = [param_results['alpha'][a]['best_fitness'] for a in alpha_vals]
    axes[1, 0].plot(alpha_vals, alpha_fitness, 'bo-', linewidth=2, markersize=8)
    axes[1, 0].set_xlabel('Alpha (α)')
    axes[1, 0].set_ylabel('Best Fitness')
    axes[1, 0].set_title('Parameter Sensitivity - Alpha')
    axes[1, 0].grid(True)
    axes[1, 0].set_xscale('log')
    
    # Pa sensitivity
    pa_vals = list(param_results['pa'].keys())
    pa_fitness = [param_results['pa'][p]['best_fitness'] for p in pa_vals]
    axes[1, 1].plot(pa_vals, pa_fitness, 'ro-', linewidth=2, markersize=8)
    axes[1, 1].set_xlabel('Discovery Rate (pa)')
    axes[1, 1].set_ylabel('Best Fitness')
    axes[1, 1].set_title('Parameter Sensitivity - Discovery Rate')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plt.show()

# Main execution
if __name__ == "__main__":
    print("Cuckoo Search Algorithm Implementation")
    print("=" * 50)
    
    # Task A - Core Implementation
    csa_results = task_a()
    
    # Task B - Parameter Sensitivity
    param_results = task_b()
    
    # Task C - PSO Comparison
    comparison_results = task_c()
    
    # Task D - Visualization
    visualize_results(csa_results, comparison_results)
    
    # Summary Report
    print("\n" + "="*50)
    print("SUMMARY REPORT")
    print("="*50)
    
    print("\nBest Results Summary:")
    for func_name in ['Rastrigin', 'Ackley', 'Schwefel']:
        print(f"\n{func_name} Function:")
        for dim in [2, 30]:
            csa_fitness = csa_results[func_name][dim]['best_fitness']
            pso_fitness = comparison_results[func_name][dim]['PSO']['best_fitness']
            print(f"  {dim}D - CSA: {csa_fitness:.6f}, PSO: {pso_fitness:.6f}")
            if csa_fitness < pso_fitness:
                print(f"       Winner: CSA (better by {pso_fitness - csa_fitness:.6f})")
            else:
                print(f"       Winner: PSO (better by {csa_fitness - pso_fitness:.6f})")
    
    print("\nParameter Recommendations:")
    print("- Alpha (α): 0.01-0.1 for better convergence")
    print("- Discovery rate (pa): 0.25 provides good balance")
    print("- CSA generally performs well on multimodal functions")
    print("- PSO may converge faster but CSA explores better")