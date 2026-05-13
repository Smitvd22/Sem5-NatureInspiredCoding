import random
import matplotlib.pyplot as plt
import numpy as np

def f(x):
    return x**2 - 6*x + 8

def get_neighbors(x):
    return [n for n in [x - 1, x + 1] if -10 <= n <= 10]

def greedy_hill_climbing(start_x):
    current_x = start_x
    path = [current_x]
    while True:
        neighbors = get_neighbors(current_x)
        best_x = min(neighbors + [current_x], key=f)
        if best_x == current_x:
            break
        current_x = best_x
        path.append(current_x)
    return current_x, f(current_x), path

def randomized_search(start_x, max_steps=25):
    current_x = start_x
    path = [current_x]
    for _ in range(max_steps):
        neighbors = get_neighbors(current_x)
        if not neighbors:
            break
        neighbor = random.choice(neighbors)
        if f(neighbor) < f(current_x):
            current_x = neighbor
            path.append(current_x)
    return current_x, f(current_x), path

def sensitivity_analysis():
    print("\n" + "="*50)
    print("TASK 5: SENSITIVITY ANALYSIS")
    print("="*50)
    starts = [-10, -5, 0, 5, 10]
    results = []
    print(f"{'Start':<6} {'End':<6} {'f(x)':<8} {'Steps':<6} Path")
    print("-" * 50)
    for start in starts:
        end_x, end_val, path = greedy_hill_climbing(start)
        results.append((start, end_x, end_val, path))
        path_str = ' → '.join(map(str, path[:5]))
        if len(path) > 5:
            path_str += " → ..."
        print(f"{start:<6} {end_x:<6} {end_val:<8.1f} {len(path)-1:<6} {path_str}")
    return results

def hybrid_search(max_restarts=5):
    print("\n" + "="*50)
    print("TASK 6: HYBRID SEARCH")
    print("="*50)
    restarts = 0
    all_results = []
    visited_minima = set()

    for attempt in range(max_restarts + 1):
        start_x = random.randint(-10, 10)
        end_x, end_val, path = greedy_hill_climbing(start_x)
        all_results.append((start_x, end_x, end_val, path, attempt > 0))
        visited_minima.add(end_x)

        attempt_type = f"Restart {attempt}" if attempt > 0 else "Initial"
        print(f"{attempt_type}: x={start_x} → x={end_x}, f(x)={end_val}")

        if end_val <= -1.0:
            print(f"✓ Global minimum found after {restarts} restart(s)")
            break

        if attempt > 0:
            restarts += 1

    return all_results, restarts

def factory_optimization():
    print("\n" + "="*50)
    print("TASK 7: FACTORY OPTIMIZATION")
    print("="*50)
    print("Maximize: 40A + 30B")
    print("Constraints: 2A + B ≤ 100, 3A + 4B ≤ 240, A,B ≥ 0")

    corners = [
        (0, 0, "Origin"),
        (0, 60, "B-axis (raw material limit)"),
        (50, 0, "A-axis (machine time limit)"),
        (32, 36, "Intersection of constraints")
    ]

    print(f"\n{'Point':<30} {'A':<4} {'B':<4} {'Profit'}")
    print("-" * 45)

    best_profit = 0
    best_solution = None
    for a, b, desc in corners:
        if (2*a + b <= 100) and (3*a + 4*b <= 240) and a >= 0 and b >= 0:
            profit = 40*a + 30*b
            print(f"{desc:<30} {a:<4} {b:<4} ${profit}")
            if profit > best_profit:
                best_profit = profit
                best_solution = (a, b)

    if best_solution:
        a, b = best_solution
        print(f"\n✓ Optimal: A={a}, B={b}, Max Profit=${best_profit}")


# Task 4: Discussion
def discussion():
    print("\n" + "="*50)
    print("TASK 4: DISCUSSION")
    print("="*50)
    print("1. ALGORITHM COMPARISON:")
    print("   Greedy HC: Fast, deterministic, finds local minimum.")
    print("   Randomized: Exploratory, can escape local minima.")
    print("\n2. WHEN GREEDY FAILS:")
    print("   - Multi-modal functions.")
    print("   - Flat plateau regions.")
    print("\n3. ROLE OF RANDOMNESS:")
    print("   - Helps escape local minima.")
    print("\n4. INITIALIZATION IMPACT:")
    print("   - Strongly influences greedy search outcome.")


# Visualization
def plot_results(greedy_results, random_results, sensitivity_results):
    x_vals = np.linspace(-10, 10, 200)
    y_vals = [f(x) for x in x_vals]

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # Greedy Hill Climbing paths
    ax1.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    for start_x, end_x, end_val, path in greedy_results:
        ax1.plot(path, [f(p) for p in path], 'o-', label=f"Start {start_x}")
        ax1.scatter(end_x, end_val, s=80, marker='*')
    ax1.set_title("Greedy Hill Climbing")
    ax1.legend()

    # Randomized Search paths
    ax2.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    for start_x, end_x, end_val, path in random_results:
        ax2.plot(path, [f(p) for p in path], 'o--', label=f"Start {start_x}")
        ax2.scatter(end_x, end_val, s=80, marker='s')
    ax2.set_title("Randomized Search")
    ax2.legend()

    # Sensitivity Analysis
    ax3.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    for start_x, end_x, end_val, path in sensitivity_results:
        ax3.plot(path, [f(p) for p in path], 'o-', label=f"Start {start_x}")
        ax3.scatter(end_x, end_val, s=80, marker='*')
    ax3.set_title("Sensitivity Analysis")
    ax3.legend()

    # Function landscape
    ax4.plot(x_vals, y_vals, 'b-', linewidth=3)
    ax4.scatter(3, -1, color='gold', s=200, marker='*', edgecolor='black', linewidth=2)
    ax4.set_title("Function Landscape")

    plt.tight_layout()
    plt.show()

def plot_hybrid_search(hybrid_results):
    plt.figure(figsize=(10, 6))
    x_vals = np.linspace(-10, 10, 200)
    y_vals = [f(x) for x in x_vals]
    
    plt.plot(x_vals, y_vals, 'b-', linewidth=2, label='f(x)')
    
    colors = plt.cm.viridis(np.linspace(0, 1, len(hybrid_results)))
    
    for i, (start_x, end_x, end_val, path, is_restart) in enumerate(hybrid_results):
        label = f"Restart {i}" if is_restart else "Initial"
        plt.plot(path, [f(p) for p in path], 'o-', color=colors[i], label=label)
        plt.scatter(end_x, end_val, s=100, marker='*', color=colors[i])
    
    plt.title("Hybrid Search with Restarts")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_factory_optimization():
    plt.figure(figsize=(8, 6))
    
    # Plot the feasible region
    x = np.linspace(0, 60, 100)
    y1 = 100 - 2*x  # 2A + B ≤ 100
    y2 = (240 - 3*x) / 4  # 3A + 4B ≤ 240
    
    # Create a mask for valid values (non-negative)
    mask1 = y1 >= 0
    mask2 = y2 >= 0
    
    plt.plot(x[mask1], y1[mask1], 'r-', label='2A + B ≤ 100', linewidth=2)
    plt.plot(x[mask2], y2[mask2], 'b-', label='3A + 4B ≤ 240', linewidth=2)
    plt.axhline(y=0, color='k', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='k', linestyle='-', alpha=0.3)
    
    # Shade the feasible region
    x_fill = np.linspace(0, 50, 100)
    y_upper = np.minimum(100 - 2*x_fill, (240 - 3*x_fill) / 4)
    y_upper = np.maximum(y_upper, 0)  # Ensure non-negative
    
    plt.fill_between(x_fill, 0, y_upper, alpha=0.2, color='green')
    
    # Plot corners
    corners = [
        (0, 0, "Origin"),
        (0, 60, "B-axis"),
        (50, 0, "A-axis"),
        (32, 36, "Intersection")
    ]
    
    for a, b, label in corners:
        if 2*a + b <= 100 and 3*a + 4*b <= 240 and a >= 0 and b >= 0:
            profit = 40*a + 30*b
            plt.scatter(a, b, s=100, color='purple')
            plt.annotate(f"{label}\nProfit=${profit}", (a, b), 
                         xytext=(10, 10), textcoords='offset points')
    
    # Highlight optimal solution
    plt.scatter(32, 36, s=200, color='gold', edgecolor='black', zorder=5, marker='*')
    
    # Add profit contours
    profit_levels = [500, 1000, 1500, 2000, 2500]
    for profit in profit_levels:
        a_vals = np.linspace(0, 60, 100)
        b_vals = (profit - 40*a_vals) / 30
        mask = (b_vals >= 0)
        if any(mask):
            plt.plot(a_vals[mask], b_vals[mask], 'g--', alpha=0.5)
            # Label the contour line
            mid_idx = len(a_vals[mask]) // 2
            if mid_idx > 0:
                plt.annotate(f"${profit}", 
                            (a_vals[mask][mid_idx], b_vals[mask][mid_idx]),
                            color='green', fontsize=8)
    
    plt.xlabel('A (units)')
    plt.ylabel('B (units)')
    plt.title('Factory Optimization')
    plt.xlim(0, 60)
    plt.ylim(0, 70)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

def plot_convergence_comparison(greedy_results, random_results):
    plt.figure(figsize=(10, 6))
    
    # Plot convergence of greedy hill climbing
    for i, (start_x, end_x, end_val, path) in enumerate(greedy_results):
        y_values = [f(x) for x in path]
        plt.plot(range(len(path)), y_values, 'o-', label=f"Greedy from {start_x}")
    
    # Plot convergence of randomized search
    for i, (start_x, end_x, end_val, path) in enumerate(random_results):
        y_values = [f(x) for x in path]
        plt.plot(range(len(path)), y_values, 's--', label=f"Random from {start_x}")
    
    plt.axhline(y=-1, color='r', linestyle='-', label='Global minimum')
    
    plt.xlabel('Steps')
    plt.ylabel('Function Value f(x)')
    plt.title('Convergence Comparison')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def enhanced_plots(greedy_results, random_results, sensitivity_results, hybrid_results):
    # Original plots
    plot_results(greedy_results, random_results, sensitivity_results)
    plot_hybrid_search(hybrid_results)
    plot_factory_optimization()
    plot_convergence_comparison(greedy_results, random_results)

# Main driver
def main():
    random.seed(42)

    print("="*50)
    print("LOCAL SEARCH ALGORITHMS")
    print("="*50)

    # Greedy Hill Climbing (Task 1)
    greedy_results = []
    for start in [0, -10]:
        end_x, end_val, path = greedy_hill_climbing(start)
        greedy_results.append((start, end_x, end_val, path))
        print(f"Greedy from {start}: {path} → x={end_x}, f(x)={end_val}")

    # Randomized Search (Task 2)
    print("\nRandomized Search:")
    random_results = []
    for trial in range(3):
        start_x = random.randint(-10, 10)
        end_x, end_val, path = randomized_search(start_x)
        random_results.append((start_x, end_x, end_val, path))
        print(f"Trial {trial+1}: Start={start_x} → End=x={end_x}, f(x)={end_val}")

    # Task 4: Discussion
    discussion()

    # Task 5: Sensitivity Analysis
    sensitivity_results = sensitivity_analysis()

    # Task 6: Hybrid Search
    hybrid_results, restarts = hybrid_search()

    # Task 7: Factory Optimization
    factory_optimization()

    # Enhanced Visualization
    print("\nGenerating enhanced plots...")
    enhanced_plots(greedy_results, random_results, sensitivity_results, hybrid_results)
    print("\nSUMMARY COMPLETE")


if __name__ == "__main__":
    main()
