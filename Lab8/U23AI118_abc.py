import numpy as np
import matplotlib.pyplot as plt
import time
from scipy import stats
from dataclasses import dataclass
from typing import List, Tuple, Callable
import warnings
warnings.filterwarnings('ignore')

@dataclass
class OptimizationResult:
    """Store optimization results"""
    best_fitness: float
    best_solution: np.ndarray
    convergence_curve: List[float]
    execution_time: float
    diversity_curve: List[float]

class BenchmarkFunctions:
    """Benchmark test functions for continuous optimization"""
    
    @staticmethod
    def rastrigin(x):
        """Rastrigin function - multimodal, non-convex"""
        n = len(x)
        return 10 * n + sum(xi**2 - 10 * np.cos(2 * np.pi * xi) for xi in x)
    
    @staticmethod
    def sphere(x):
        """Sphere function - convex, unimodal"""
        return sum(xi**2 for xi in x)
    
    @staticmethod
    def griewank(x):
        """Griewank function - oscillatory landscape"""
        sum_sq = sum(xi**2 for xi in x) / 4000
        prod_cos = np.prod([np.cos(xi / np.sqrt(i + 1)) for i, xi in enumerate(x)])
        return sum_sq - prod_cos + 1
    
    @staticmethod
    def ackley(x):
        """Ackley function - harder multimodal case"""
        n = len(x)
        sum_sq = sum(xi**2 for xi in x)
        sum_cos = sum(np.cos(2 * np.pi * xi) for xi in x)
        return -20 * np.exp(-0.2 * np.sqrt(sum_sq / n)) - np.exp(sum_cos / n) + 20 + np.e

class ArtificialBeeColony:
    """Artificial Bee Colony Algorithm Implementation"""
    
    def __init__(self, colony_size=50, max_iterations=1000, scout_limit=100, 
                 bounds=(-5.12, 5.12), dim=30, dynamic_colony=False):
        self.colony_size = colony_size
        self.max_iterations = max_iterations
        self.scout_limit = scout_limit
        self.bounds = bounds
        self.dim = dim
        self.dynamic_colony = dynamic_colony
        
        # Initialize population
        self.population = np.random.uniform(bounds[0], bounds[1], (colony_size, dim))
        self.fitness = np.zeros(colony_size)
        self.trial_counter = np.zeros(colony_size)
        
        # Best solution tracking
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
        self.diversity_curve = []
    
    def calculate_fitness(self, solution, func):
        """Calculate fitness (minimize)"""
        return func(solution)
    
    def calculate_probability(self):
        """Calculate selection probability for onlooker bees"""
        # Convert minimization to maximization for probability calculation
        max_fitness = max(self.fitness) if max(self.fitness) > 0 else 1
        adjusted_fitness = max_fitness - self.fitness + 1e-10
        total_fitness = sum(adjusted_fitness)
        return adjusted_fitness / total_fitness
    
    def generate_neighbor(self, i, strategy='default'):
        """Generate neighbor solution with different strategies"""
        neighbor = self.population[i].copy()
        
        if strategy == 'default':
            # Standard ABC neighbor generation
            k = np.random.randint(0, self.colony_size)
            while k == i:
                k = np.random.randint(0, self.colony_size)
            
            j = np.random.randint(0, self.dim)
            phi = np.random.uniform(-1, 1)
            neighbor[j] = self.population[i][j] + phi * (self.population[i][j] - self.population[k][j])
        
        elif strategy == 'best':
            # Use best solution in neighbor generation
            j = np.random.randint(0, self.dim)
            phi = np.random.uniform(-1, 1)
            neighbor[j] = self.population[i][j] + phi * (self.best_solution[j] - self.population[i][j])
        
        elif strategy == 'multiple':
            # Use multiple random dimensions
            num_dims = np.random.randint(1, min(5, self.dim))
            dims = np.random.choice(self.dim, num_dims, replace=False)
            k = np.random.randint(0, self.colony_size)
            while k == i:
                k = np.random.randint(0, self.colony_size)
            
            for j in dims:
                phi = np.random.uniform(-1, 1)
                neighbor[j] = self.population[i][j] + phi * (self.population[i][j] - self.population[k][j])
        
        # Boundary handling
        neighbor = np.clip(neighbor, self.bounds[0], self.bounds[1])
        return neighbor
    
    def calculate_diversity(self):
        """Calculate population diversity"""
        if len(self.population) < 2:
            return 0.0
        
        center = np.mean(self.population, axis=0)
        distances = [np.linalg.norm(sol - center) for sol in self.population]
        return np.mean(distances)
    
    def employed_bee_phase(self, func, strategy='default'):
        """Employed bee phase"""
        for i in range(self.colony_size):
            neighbor = self.generate_neighbor(i, strategy)
            neighbor_fitness = self.calculate_fitness(neighbor, func)
            
            # Greedy selection
            if neighbor_fitness < self.fitness[i]:
                self.population[i] = neighbor
                self.fitness[i] = neighbor_fitness
                self.trial_counter[i] = 0
                
                # Update best solution
                if neighbor_fitness < self.best_fitness:
                    self.best_fitness = neighbor_fitness
                    self.best_solution = neighbor.copy()
            else:
                self.trial_counter[i] += 1
    
    def onlooker_bee_phase(self, func, strategy='default'):
        """Onlooker bee phase"""
        probabilities = self.calculate_probability()
        
        for _ in range(self.colony_size):
            # Select source based on probability
            selected_idx = np.random.choice(self.colony_size, p=probabilities)
            
            neighbor = self.generate_neighbor(selected_idx, strategy)
            neighbor_fitness = self.calculate_fitness(neighbor, func)
            
            # Greedy selection
            if neighbor_fitness < self.fitness[selected_idx]:
                self.population[selected_idx] = neighbor
                self.fitness[selected_idx] = neighbor_fitness
                self.trial_counter[selected_idx] = 0
                
                # Update best solution
                if neighbor_fitness < self.best_fitness:
                    self.best_fitness = neighbor_fitness
                    self.best_solution = neighbor.copy()
            else:
                self.trial_counter[selected_idx] += 1
    
    def scout_bee_phase(self):
        """Scout bee phase"""
        abandoned_indices = np.where(self.trial_counter >= self.scout_limit)[0]
        
        for idx in abandoned_indices:
            # Generate new random solution
            self.population[idx] = np.random.uniform(
                self.bounds[0], self.bounds[1], self.dim
            )
            self.trial_counter[idx] = 0
    
    def dynamic_colony_adjustment(self, iteration):
        """Dynamic colony size adjustment"""
        if not self.dynamic_colony:
            return
        
        # Adjust colony size based on convergence
        if iteration > 0 and iteration % 100 == 0:
            convergence_rate = abs(self.convergence_curve[-100] - self.convergence_curve[-1])
            if convergence_rate < 1e-6 and self.colony_size < 100:
                # Increase colony size if convergence is slow
                self.colony_size += 10
                new_solutions = np.random.uniform(
                    self.bounds[0], self.bounds[1], (10, self.dim)
                )
                self.population = np.vstack([self.population, new_solutions])
                self.fitness = np.hstack([self.fitness, np.zeros(10)])
                self.trial_counter = np.hstack([self.trial_counter, np.zeros(10)])
    
    def optimize(self, func, strategy='default'):
        """Main optimization loop"""
        start_time = time.time()
        
        # Initialize fitness
        for i in range(self.colony_size):
            self.fitness[i] = self.calculate_fitness(self.population[i], func)
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_solution = self.population[i].copy()
        
        # Main loop
        for iteration in range(self.max_iterations):
            # Three phases of ABC
            self.employed_bee_phase(func, strategy)
            self.onlooker_bee_phase(func, strategy)
            self.scout_bee_phase()
            
            # Dynamic adjustment
            self.dynamic_colony_adjustment(iteration)
            
            # Record convergence and diversity
            self.convergence_curve.append(self.best_fitness)
            self.diversity_curve.append(self.calculate_diversity())
        
        execution_time = time.time() - start_time
        
        return OptimizationResult(
            best_fitness=self.best_fitness,
            best_solution=self.best_solution,
            convergence_curve=self.convergence_curve,
            execution_time=execution_time,
            diversity_curve=self.diversity_curve
        )

class BatAlgorithm:
    """Bat Algorithm for comparison"""
    
    def __init__(self, pop_size=50, max_iterations=1000, bounds=(-5.12, 5.12), dim=30):
        self.pop_size = pop_size
        self.max_iterations = max_iterations
        self.bounds = bounds
        self.dim = dim
        
        # BA parameters
        self.A = 0.5  # Loudness
        self.r = 0.5  # Pulse rate
        self.fmin, self.fmax = 0, 2
        
        # Initialize population
        self.population = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))
        self.velocity = np.zeros((pop_size, dim))
        self.frequency = np.zeros(pop_size)
        self.fitness = np.zeros(pop_size)
        
        self.best_solution = None
        self.best_fitness = float('inf')
        self.convergence_curve = []
    
    def optimize(self, func):
        """Bat Algorithm optimization"""
        start_time = time.time()
        
        # Initialize fitness
        for i in range(self.pop_size):
            self.fitness[i] = func(self.population[i])
            if self.fitness[i] < self.best_fitness:
                self.best_fitness = self.fitness[i]
                self.best_solution = self.population[i].copy()
        
        for iteration in range(self.max_iterations):
            for i in range(self.pop_size):
                # Update frequency, velocity, and position
                self.frequency[i] = self.fmin + (self.fmax - self.fmin) * np.random.random()
                self.velocity[i] += (self.population[i] - self.best_solution) * self.frequency[i]
                new_position = self.population[i] + self.velocity[i]
                
                # Local search
                if np.random.random() > self.r:
                    new_position = self.best_solution + 0.1 * np.random.randn(self.dim)
                
                # Boundary handling
                new_position = np.clip(new_position, self.bounds[0], self.bounds[1])
                
                # Evaluate new solution
                new_fitness = func(new_position)
                
                # Accept new solution
                if new_fitness < self.fitness[i] and np.random.random() < self.A:
                    self.population[i] = new_position
                    self.fitness[i] = new_fitness
                    
                    if new_fitness < self.best_fitness:
                        self.best_fitness = new_fitness
                        self.best_solution = new_position.copy()
            
            self.convergence_curve.append(self.best_fitness)
        
        execution_time = time.time() - start_time
        
        return OptimizationResult(
            best_fitness=self.best_fitness,
            best_solution=self.best_solution,
            convergence_curve=self.convergence_curve,
            execution_time=execution_time,
            diversity_curve=[]
        )

class ParticleSwarmOptimization:
    """Particle Swarm Optimization for comparison"""
    
    def __init__(self, pop_size=50, max_iterations=1000, bounds=(-5.12, 5.12), dim=30):
        self.pop_size = pop_size
        self.max_iterations = max_iterations
        self.bounds = bounds
        self.dim = dim
        
        # PSO parameters
        self.w = 0.9  # Inertia weight
        self.c1 = 2.0  # Cognitive parameter
        self.c2 = 2.0  # Social parameter
        
        # Initialize population
        self.population = np.random.uniform(bounds[0], bounds[1], (pop_size, dim))
        self.velocity = np.random.uniform(-1, 1, (pop_size, dim))
        self.pbest = self.population.copy()
        self.pbest_fitness = np.full(pop_size, float('inf'))
        
        self.gbest = None
        self.gbest_fitness = float('inf')
        self.convergence_curve = []
    
    def optimize(self, func):
        """PSO optimization"""
        start_time = time.time()
        
        # Initialize fitness
        for i in range(self.pop_size):
            fitness = func(self.population[i])
            self.pbest_fitness[i] = fitness
            
            if fitness < self.gbest_fitness:
                self.gbest_fitness = fitness
                self.gbest = self.population[i].copy()
        
        for iteration in range(self.max_iterations):
            for i in range(self.pop_size):
                # Update velocity
                r1, r2 = np.random.random(self.dim), np.random.random(self.dim)
                cognitive = self.c1 * r1 * (self.pbest[i] - self.population[i])
                social = self.c2 * r2 * (self.gbest - self.population[i])
                
                self.velocity[i] = self.w * self.velocity[i] + cognitive + social
                
                # Update position
                self.population[i] += self.velocity[i]
                
                # Boundary handling
                self.population[i] = np.clip(self.population[i], self.bounds[0], self.bounds[1])
                
                # Evaluate fitness
                fitness = func(self.population[i])
                
                # Update personal best
                if fitness < self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness
                    self.pbest[i] = self.population[i].copy()
                    
                    # Update global best
                    if fitness < self.gbest_fitness:
                        self.gbest_fitness = fitness
                        self.gbest = self.population[i].copy()
            
            self.convergence_curve.append(self.gbest_fitness)
            
            # Update inertia weight
            self.w = 0.9 - 0.5 * iteration / self.max_iterations
        
        execution_time = time.time() - start_time
        
        return OptimizationResult(
            best_fitness=self.gbest_fitness,
            best_solution=self.gbest,
            convergence_curve=self.convergence_curve,
            execution_time=execution_time,
            diversity_curve=[]
        )

class HybridABC(ArtificialBeeColony):
    """Hybrid ABC with local search (Hill Climbing)"""
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_search_prob = 0.1  # Probability of applying local search
    
    def hill_climbing(self, solution, func, steps=10):
        """Simple hill climbing local search"""
        current_solution = solution.copy()
        current_fitness = func(current_solution)
        
        for _ in range(steps):
            # Generate neighbor by small perturbation
            neighbor = current_solution + np.random.normal(0, 0.1, self.dim)
            neighbor = np.clip(neighbor, self.bounds[0], self.bounds[1])
            
            neighbor_fitness = func(neighbor)
            
            if neighbor_fitness < current_fitness:
                current_solution = neighbor
                current_fitness = neighbor_fitness
            else:
                break  # Stop if no improvement
        
        return current_solution, current_fitness
    
    def optimize(self, func, strategy='default'):
        """Hybrid optimization with local search"""
        result = super().optimize(func, strategy)
        
        # Apply local search to best solution
        if np.random.random() < self.local_search_prob:
            improved_solution, improved_fitness = self.hill_climbing(
                self.best_solution, func
            )
            
            if improved_fitness < self.best_fitness:
                result.best_solution = improved_solution
                result.best_fitness = improved_fitness
        
        return result

class OptimizationBenchmark:
    """Comprehensive benchmarking and analysis"""
    
    def __init__(self):
        self.functions = {
            'Rastrigin': BenchmarkFunctions.rastrigin,
            'Sphere': BenchmarkFunctions.sphere,
            'Griewank': BenchmarkFunctions.griewank,
            'Ackley': BenchmarkFunctions.ackley
        }
        
        self.algorithms = {
            'ABC': ArtificialBeeColony,
            'Hybrid_ABC': HybridABC,
            'BA': BatAlgorithm,
            'PSO': ParticleSwarmOptimization
        }
    
    def run_experiments(self, num_runs=30, max_iterations=1000):
        """Run comprehensive experiments"""
        results = {}
        
        for func_name, func in self.functions.items():
            print(f"\nTesting {func_name} function...")
            results[func_name] = {}
            
            for alg_name, alg_class in self.algorithms.items():
                print(f"  Running {alg_name}...")
                run_results = []
                
                for run in range(num_runs):
                    if alg_name in ['ABC', 'Hybrid_ABC']:
                        optimizer = alg_class(
                            colony_size=50,
                            max_iterations=max_iterations,
                            scout_limit=100,
                            bounds=(-5.12, 5.12),
                            dim=30
                        )
                    else:
                        optimizer = alg_class(
                            pop_size=50,
                            max_iterations=max_iterations,
                            bounds=(-5.12, 5.12),
                            dim=30
                        )
                    
                    result = optimizer.optimize(func)
                    run_results.append(result)
                
                results[func_name][alg_name] = run_results
        
        return results
    
    def analyze_results(self, results):
        """Analyze and compare results"""
        analysis = {}
        
        for func_name in results:
            analysis[func_name] = {}
            
            for alg_name in results[func_name]:
                run_results = results[func_name][alg_name]
                
                # Extract statistics
                best_fitnesses = [r.best_fitness for r in run_results]
                execution_times = [r.execution_time for r in run_results]
                
                analysis[func_name][alg_name] = {
                    'mean_fitness': np.mean(best_fitnesses),
                    'std_fitness': np.std(best_fitnesses),
                    'best_fitness': min(best_fitnesses),
                    'worst_fitness': max(best_fitnesses),
                    'mean_time': np.mean(execution_times),
                    'convergence_curves': [r.convergence_curve for r in run_results]
                }
        
        return analysis
    
    def statistical_tests(self, results):
        """Perform statistical significance tests"""
        test_results = {}
        
        for func_name in results:
            test_results[func_name] = {}
            algorithms = list(results[func_name].keys())
            
            for i, alg1 in enumerate(algorithms):
                for alg2 in algorithms[i+1:]:
                    fitness1 = [r.best_fitness for r in results[func_name][alg1]]
                    fitness2 = [r.best_fitness for r in results[func_name][alg2]]
                    
                    # Wilcoxon rank-sum test (non-parametric)
                    statistic, p_value = stats.ranksums(fitness1, fitness2)
                    
                    test_results[func_name][f'{alg1}_vs_{alg2}'] = {
                        'statistic': statistic,
                        'p_value': p_value,
                        'significant': p_value < 0.05
                    }
        
        return test_results
    
    def parameter_sensitivity(self, func, colony_sizes, scout_limits, num_runs=10):
        """Parameter sensitivity analysis for ABC"""
        sensitivity_results = {}
        
        for colony_size in colony_sizes:
            for scout_limit in scout_limits:
                key = f'CS_{colony_size}_SL_{scout_limit}'
                results = []
                
                for _ in range(num_runs):
                    abc = ArtificialBeeColony(
                        colony_size=colony_size,
                        scout_limit=scout_limit,
                        max_iterations=500,
                        bounds=(-5.12, 5.12),
                        dim=30
                    )
                    
                    result = abc.optimize(func)
                    results.append(result.best_fitness)
                
                sensitivity_results[key] = {
                    'mean': np.mean(results),
                    'std': np.std(results),
                    'colony_size': colony_size,
                    'scout_limit': scout_limit
                }
        
        return sensitivity_results
    
    def plot_results(self, analysis, save_plots=True):
        """Generate comprehensive plots"""
        # 1. Convergence curves comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.flatten()
        
        for i, (func_name, func_results) in enumerate(analysis.items()):
            ax = axes[i]
            
            for alg_name, alg_data in func_results.items():
                # Plot mean convergence curve
                curves = alg_data['convergence_curves']
                mean_curve = np.mean(curves, axis=0)
                std_curve = np.std(curves, axis=0)
                
                iterations = range(len(mean_curve))
                ax.plot(iterations, mean_curve, label=alg_name, linewidth=2)
                ax.fill_between(iterations, 
                               mean_curve - std_curve, 
                               mean_curve + std_curve, 
                               alpha=0.3)
            
            ax.set_xlabel('Iterations')
            ax.set_ylabel('Best Fitness')
            ax.set_title(f'{func_name} Function')
            ax.set_yscale('log')
            ax.legend()
            ax.grid(True)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('convergence_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Performance comparison bar chart
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, (func_name, func_results) in enumerate(analysis.items()):
            ax = axes[i]
            
            algorithms = list(func_results.keys())
            means = [func_results[alg]['mean_fitness'] for alg in algorithms]
            stds = [func_results[alg]['std_fitness'] for alg in algorithms]
            
            bars = ax.bar(algorithms, means, yerr=stds, capsize=5, alpha=0.7)
            ax.set_ylabel('Mean Best Fitness')
            ax.set_title(f'{func_name} Function Performance')
            ax.set_yscale('log')
            
            # Add value labels on bars
            for bar, mean in zip(bars, means):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{mean:.2e}', ha='center', va='bottom', rotation=45)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('performance_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self, analysis, statistical_tests):
        """Print comprehensive summary"""
        print("\n" + "="*80)
        print("OPTIMIZATION RESULTS SUMMARY")
        print("="*80)
        
        for func_name, func_results in analysis.items():
            print(f"\n{func_name.upper()} FUNCTION:")
            print("-" * 50)
            
            # Sort algorithms by performance
            sorted_algs = sorted(func_results.items(), 
                               key=lambda x: x[1]['mean_fitness'])
            
            for alg_name, results in sorted_algs:
                print(f"{alg_name:12} | "
                      f"Mean: {results['mean_fitness']:.6e} ± {results['std_fitness']:.6e} | "
                      f"Best: {results['best_fitness']:.6e} | "
                      f"Time: {results['mean_time']:.3f}s")
        
        print("\n" + "="*80)
        print("STATISTICAL SIGNIFICANCE TESTS")
        print("="*80)
        
        for func_name, tests in statistical_tests.items():
            print(f"\n{func_name.upper()}:")
            for comparison, test_result in tests.items():
                significance = "***" if test_result['significant'] else "n.s."
                print(f"  {comparison:20} | p-value: {test_result['p_value']:.6f} {significance}")

def main():
    """Main execution function"""
    print("Artificial Bee Colony (ABC) Optimization Benchmark")
    print("=" * 60)
    
    # Initialize benchmark
    benchmark = OptimizationBenchmark()
    
    # Run experiments (reduced runs for demo)
    print("Running experiments... (This may take a few minutes)")
    results = benchmark.run_experiments(num_runs=10, max_iterations=500)
    
    # Analyze results
    analysis = benchmark.analyze_results(results)
    statistical_tests = benchmark.statistical_tests(results)
    
    # Print summary
    benchmark.print_summary(analysis, statistical_tests)
    
    # Generate plots
    benchmark.plot_results(analysis)
    
    # Parameter sensitivity analysis
    print("\nPerforming parameter sensitivity analysis...")
    sensitivity = benchmark.parameter_sensitivity(
        BenchmarkFunctions.rastrigin,
        colony_sizes=[20, 40, 60],
        scout_limits=[50, 100, 150],
        num_runs=5
    )
    
    print("\nParameter Sensitivity Results (Rastrigin):")
    print("-" * 50)
    for key, result in sensitivity.items():
        print(f"{key}: {result['mean']:.6e} ± {result['std']:.6e}")
    
    # Test different ABC strategies
    print("\nTesting ABC neighborhood strategies...")
    abc_strategies = ['default', 'best', 'multiple']
    
    for strategy in abc_strategies:
        abc = ArtificialBeeColony(max_iterations=200)
        result = abc.optimize(BenchmarkFunctions.rastrigin, strategy=strategy)
        print(f"Strategy '{strategy}': {result.best_fitness:.6e}")
    
    print("\nBenchmark completed successfully!")

if __name__ == "__main__":
    main()
