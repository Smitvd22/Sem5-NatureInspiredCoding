import numpy as np
from typing import Callable, Tuple, List, Dict
import random

import matplotlib.pyplot as plt

class DifferentialEvolution:
    def __init__(self, 
                 objective_func: Callable,
                 bounds: List[Tuple[float, float]],
                 pop_size: int = 50,
                 max_iter: int = 1000,
                 F: float = 0.5,
                 CR: float = 0.7,
                 strategy: str = 'rand',
                 constraint_handling: str = 'reflect'):
        """
        Differential Evolution Algorithm Implementation
        
        Parameters:
        - objective_func: Function to minimize
        - bounds: List of (min, max) tuples for each dimension
        - pop_size: Population size
        - max_iter: Maximum iterations
        - F: Mutation factor (0 < F <= 2)
        - CR: Crossover rate (0 <= CR <= 1)
        - strategy: 'rand', 'best', or 'current-to-best'
        - constraint_handling: 'reflect' or 'reinitialize'
        """
        self.objective_func = objective_func
        self.bounds = bounds
        self.dim = len(bounds)
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.F = F
        self.CR = CR
        self.strategy = strategy
        self.constraint_handling = constraint_handling
        
        # Initialize population
        self.population = self._initialize_population()
        self.fitness = np.array([self.objective_func(ind) for ind in self.population])
        self.best_idx = np.argmin(self.fitness)
        self.best_solution = self.population[self.best_idx].copy()
        self.best_fitness = self.fitness[self.best_idx]
        
        # History tracking
        self.fitness_history = []
        self.best_fitness_history = []

    def _initialize_population(self) -> np.ndarray:
        """Initialize random population within bounds"""
        population = np.zeros((self.pop_size, self.dim))
        for i in range(self.dim):
            low, high = self.bounds[i]
            population[:, i] = np.random.uniform(low, high, self.pop_size)
        return population

    def _handle_constraints(self, solution: np.ndarray) -> np.ndarray:
        """Handle boundary constraints"""
        if self.constraint_handling == 'reflect':
            for i in range(self.dim):
                low, high = self.bounds[i]
                if solution[i] < low:
                    solution[i] = low + (low - solution[i])
                elif solution[i] > high:
                    solution[i] = high - (solution[i] - high)
                # Ensure still within bounds after reflection
                solution[i] = np.clip(solution[i], low, high)
        
        elif self.constraint_handling == 'reinitialize':
            for i in range(self.dim):
                low, high = self.bounds[i]
                if solution[i] < low or solution[i] > high:
                    solution[i] = np.random.uniform(low, high)
        
        return solution

    def _mutation(self, idx: int) -> np.ndarray:
        """Generate mutant vector based on strategy"""
        if self.strategy == 'rand':
            # DE/rand/1: v = xr1 + F * (xr2 - xr3)
            indices = list(range(self.pop_size))
            indices.remove(idx)
            r1, r2, r3 = random.sample(indices, 3)
            mutant = self.population[r1] + self.F * (self.population[r2] - self.population[r3])
        
        elif self.strategy == 'best':
            # DE/best/1: v = xbest + F * (xr1 - xr2)
            indices = list(range(self.pop_size))
            indices.remove(idx)
            r1, r2 = random.sample(indices, 2)
            mutant = self.population[self.best_idx] + self.F * (self.population[r1] - self.population[r2])
        
        elif self.strategy == 'current-to-best':
            # DE/current-to-best/1: v = xi + F * (xbest - xi) + F * (xr1 - xr2)
            indices = list(range(self.pop_size))
            indices.remove(idx)
            r1, r2 = random.sample(indices, 2)
            mutant = (self.population[idx] + 
                     self.F * (self.population[self.best_idx] - self.population[idx]) + 
                     self.F * (self.population[r1] - self.population[r2]))
        
        return self._handle_constraints(mutant)

    def _crossover(self, target: np.ndarray, mutant: np.ndarray) -> np.ndarray:
        """Binomial crossover"""
        trial = target.copy()
        jrand = random.randint(0, self.dim - 1)
        
        for j in range(self.dim):
            if random.random() <= self.CR or j == jrand:
                trial[j] = mutant[j]
        
        return trial

    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        """Run the DE optimization"""
        for generation in range(self.max_iter):
            for i in range(self.pop_size):
                # Mutation
                mutant = self._mutation(i)
                
                # Crossover
                trial = self._crossover(self.population[i], mutant)
                
                # Selection
                trial_fitness = self.objective_func(trial)
                if trial_fitness < self.fitness[i]:
                    self.population[i] = trial
                    self.fitness[i] = trial_fitness
                    
                    # Update best solution
                    if trial_fitness < self.best_fitness:
                        self.best_solution = trial.copy()
                        self.best_fitness = trial_fitness
                        self.best_idx = i
            
            # Record history
            self.fitness_history.append(np.mean(self.fitness))
            self.best_fitness_history.append(self.best_fitness)
            
            # Early stopping if target reached
            if self.best_fitness < 1e-8:
                break
        
        return self.best_solution, self.best_fitness, self.best_fitness_history

# Test Functions
def rastrigin(x):
    """Rastrigin function - multimodal with many local minima"""
    n = len(x)
    A = 10
    return A * n + np.sum(x**2 - A * np.cos(2 * np.pi * x))

def ackley(x):
    """Ackley function - multimodal with single global minimum"""
    n = len(x)
    a, b, c = 20, 0.2, 2 * np.pi
    sum1 = np.sum(x**2)
    sum2 = np.sum(np.cos(c * x))
    return -a * np.exp(-b * np.sqrt(sum1 / n)) - np.exp(sum2 / n) + a + np.exp(1)

def schwefel(x):
    """Schwefel function - deceptive multimodal function"""
    n = len(x)
    return 418.9829 * n - np.sum(x * np.sin(np.sqrt(np.abs(x))))

# Task A: Basic DE Implementation
def task_a_basic_de():
    """Test DE on benchmark functions"""
    functions = {
        'Rastrigin': rastrigin,
        'Ackley': ackley,
        'Schwefel': schwefel
    }
    
    dimensions = [2, 30]
    bounds_dict = {
        'Rastrigin': [(-5.12, 5.12)],
        'Ackley': [(-32.768, 32.768)],
        'Schwefel': [(-500, 500)]
    }
    
    results = {}
    
    for func_name, func in functions.items():
        results[func_name] = {}
        for dim in dimensions:
            bounds = bounds_dict[func_name] * dim
            
            de = DifferentialEvolution(
                objective_func=func,
                bounds=bounds,
                pop_size=50,
                max_iter=1000,
                F=0.5,
                CR=0.7
            )
            
            best_sol, best_fit, history = de.optimize()
            results[func_name][f'{dim}D'] = {
                'best_solution': best_sol,
                'best_fitness': best_fit,
                'history': history
            }
            
            print(f"{func_name} {dim}D - Best fitness: {best_fit:.6f}")
    
    return results

# Task B: Parameter Grid Search
def task_b_parameter_tuning():
    """Grid search for F and CR parameters"""
    F_values = [0.3, 0.5, 0.8]
    CR_values = [0.3, 0.6, 0.9]
    
    # Test on 2D Rastrigin
    bounds = [(-5.12, 5.12)] * 2
    target_fitness = 1e-6
    n_runs = 10
    
    results = {}
    
    for F in F_values:
        for CR in CR_values:
            run_results = []
            successful_runs = 0
            
            for run in range(n_runs):
                de = DifferentialEvolution(
                    objective_func=rastrigin,
                    bounds=bounds,
                    pop_size=30,
                    max_iter=500,
                    F=F,
                    CR=CR
                )
                
                _, best_fit, _ = de.optimize()
                run_results.append(best_fit)
                
                if best_fit < target_fitness:
                    successful_runs += 1
            
            results[f'F={F}_CR={CR}'] = {
                'mean_fitness': np.mean(run_results),
                'std_fitness': np.std(run_results),
                'success_rate': successful_runs / n_runs,
                'best_fitness': min(run_results)
            }
    
    return results

# Task C: Alternative Strategies
def task_c_strategies():
    """Compare different DE strategies"""
    strategies = ['rand', 'best', 'current-to-best']
    bounds = [(-5.12, 5.12)] * 2
    
    results = {}
    
    for strategy in strategies:
        de = DifferentialEvolution(
            objective_func=rastrigin,
            bounds=bounds,
            pop_size=50,
            max_iter=500,
            F=0.5,
            CR=0.7,
            strategy=strategy
        )
        
        best_sol, best_fit, history = de.optimize()
        results[strategy] = {
            'best_fitness': best_fit,
            'convergence_history': history
        }
        
        print(f"Strategy {strategy}: Best fitness = {best_fit:.6f}")
    
    return results

# Task D: Constraint Handling
def task_d_constraints():
    """Compare constraint handling techniques"""
    constraint_methods = ['reflect', 'reinitialize']
    bounds = [(-5.12, 5.12)] * 2
    
    results = {}
    
    for method in constraint_methods:
        de = DifferentialEvolution(
            objective_func=rastrigin,
            bounds=bounds,
            pop_size=50,
            max_iter=500,
            F=0.5,
            CR=0.7,
            constraint_handling=method
        )
        
        best_sol, best_fit, history = de.optimize()
        results[method] = {
            'best_fitness': best_fit,
            'convergence_history': history
        }
        
        print(f"Constraint handling {method}: Best fitness = {best_fit:.6f}")
    
    return results

# Plotting utilities
def plot_convergence(histories, labels, title="Convergence Comparison"):
    """Plot convergence histories"""
    plt.figure(figsize=(10, 6))
    for history, label in zip(histories, labels):
        plt.semilogy(history, label=label)
    
    plt.xlabel('Generation')
    plt.ylabel('Best Fitness (log scale)')
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.show()

def print_parameter_tuning_results(results):
    """Print parameter tuning results in table format"""
    print("\nParameter Tuning Results:")
    print("-" * 70)
    print(f"{'Parameters':<15} {'Mean Fitness':<15} {'Std Dev':<15} {'Success Rate':<15}")
    print("-" * 70)
    
    for params, result in results.items():
        print(f"{params:<15} {result['mean_fitness']:<15.6f} {result['std_fitness']:<15.6f} {result['success_rate']:<15.2%}")

if __name__ == "__main__":
    print("Differential Evolution Implementation")
    print("=" * 50)
    
    # Task A: Basic Implementation
    print("\nTask A: Basic DE Implementation")
    basic_results = task_a_basic_de()
    
    # Task B: Parameter Tuning
    print("\nTask B: Parameter Grid Search")
    tuning_results = task_b_parameter_tuning()
    print_parameter_tuning_results(tuning_results)
    
    # Task C: Strategy Comparison
    print("\nTask C: Strategy Comparison")
    strategy_results = task_c_strategies()
    
    # Plot strategy comparison
    histories = [result['convergence_history'] for result in strategy_results.values()]
    labels = list(strategy_results.keys())
    plot_convergence(histories, labels, "DE Strategy Comparison")
    
    # Task D: Constraint Handling
    print("\nTask D: Constraint Handling Comparison")
    constraint_results = task_d_constraints()
    
    # Plot constraint handling comparison
    histories = [result['convergence_history'] for result in constraint_results.values()]
    labels = list(constraint_results.keys())
    plot_convergence(histories, labels, "Constraint Handling Comparison")