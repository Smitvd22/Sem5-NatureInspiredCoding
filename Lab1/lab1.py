import matplotlib.pyplot as plt
import random as rand
import math

def f1(x):
    return x**2-4*x+4

def f2(x):
    return x*math.sin(4*x)+2*x*math.sin(20*x)

# Make FUNCTION_CHOICE = 1 for using 1st function and 2 for using 2nd function
FUNCTION_CHOICE = 1

def f(x):
    if FUNCTION_CHOICE == 1:
        return f1(x)
    else:
        return f2(x)

def brute():
    min_x = -10
    min_val = f(min_x)
    for x in range(-10,11):
        if(min_val>f(x)):
            min_val = f(x)
            min_x = x
    return min_x, min_val

def greedy_hill(x=-10):
    path=[x]
    current_val = f(x)
    
    while True:
        neighbors = []
        if x-1 >= -10:
            neighbors.append(x-1)
        if x+1 <= 10:
            neighbors.append(x+1)

        best_neighbor = None
        best_val = current_val
        
        for neighbor in neighbors:
            neighbor_val = f(neighbor)
            if neighbor_val < best_val:
                best_val = neighbor_val
                best_neighbor = neighbor
        
        if best_neighbor is None:
            break
            
        x = best_neighbor
        current_val = best_val
        path.append(x)
    
    return x, current_val, path

def restart(re=10):
    Start=[]
    End = []
    Paths = []
    Results = []
    
    for i in range(re):
        x = rand.randint(-10, 10)
        Start.append(x)
        final_x, final_val, path = greedy_hill(x)
        End.append(final_val)
        Paths.append(path)
        Results.append((x, final_x, final_val, path))
    
    return Start, End, Paths, Results

def plotter(bp, gp, restart_results=None):
    x_axis = list(range(-10, 11))
    y_axis = [f(x) for x in x_axis]

    plt.figure(figsize=(12, 8))
    
    function_name = "f(x) = x² - 4x + 4" if FUNCTION_CHOICE == 1 else "f(x) = x·sin(4x) + 2x·sin(20x)"
    plt.plot(x_axis, y_axis, label=function_name, color='blue', linewidth=2)
    plt.scatter(bp[0], bp[1], color='red', label="Brute Force Global Min", zorder=5, s=100)

    # Plot the main greedy search path
    greedy_y = [f(x) for x in gp]
    plt.plot(gp, greedy_y, 'o-', color='green', label='Greedy Search Path (start=-10)', linewidth=2, markersize=6)

    # Plot results from random restarts if provided
    if restart_results:
        colors = ['orange', 'purple', 'brown', 'pink', 'gray']
        for i, (start_x, final_x, final_val, path) in enumerate(restart_results[:5]):  # Show first 5
            path_y = [f(x) for x in path]
            color = colors[i % len(colors)]
            plt.plot(path, path_y, 'o--', color=color, alpha=0.7, 
                    label=f'Random start at x={start_x}', markersize=4)

    plt.title("Function Minimization: Brute Force vs Greedy Hill Climbing")
    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    # Adjust y-axis limits based on function choice
    if FUNCTION_CHOICE == 1:
        plt.ylim(-5, 150)
    else:
        plt.ylim(min(y_axis) - 5, max(y_axis) + 5)
    
    plt.show()


def compare_methods(bf_result, ghc_result, restart_results):
    """Generate comparison between brute force and greedy hill climbing"""
    bf_x, bf_val = bf_result
    ghc_x, ghc_val, ghc_path = ghc_result
    
    print("\n" + "="*60)
    print("COMPARISON BETWEEN OPTIMIZATION METHODS")
    print("="*60)
    
    print(f"\n1. BRUTE FORCE METHOD:")
    print(f"   - Guaranteed to find global minimum: x = {bf_x}, f(x) = {bf_val}")
    print(f"   - Evaluates all 21 points in range [-10, 10]")
    print(f"   - Time complexity: O(n) where n is the range size")
    
    print(f"\n2. GREEDY HILL CLIMBING (starting from x = -10):")
    print(f"   - Found local minimum: x = {ghc_x}, f(x) = {ghc_val}")
    print(f"   - Path taken: {' → '.join(map(str, ghc_path))}")
    print(f"   - Number of evaluations: {len(ghc_path)}")
    
    # Analyze random restart results
    unique_solutions = set()
    for start_x, final_x, final_val, path in restart_results:
        unique_solutions.add((final_x, final_val))
    
    print(f"\n3. RANDOM RESTART ANALYSIS:")
    print(f"   - Tested {len(restart_results)} different starting points")
    print(f"   - Found {len(unique_solutions)} unique local minima:")
    for final_x, final_val in sorted(unique_solutions, key=lambda x: x[1]):
        count = sum(1 for _, fx, fv, _ in restart_results if fx == final_x and fv == final_val)
        print(f"     * x = {final_x}, f(x) = {final_val} (reached {count} times)")
    
    print(f"\n4. KEY INSIGHTS:")
    if ghc_val == bf_val:
        print(f"   - Greedy hill climbing found the global minimum!")
    else:
        print(f"   - Greedy hill climbing got trapped in local minimum")
        print(f"   - Global minimum is {bf_val - ghc_val} units better")
    
    global_found = any(fv == bf_val for _, _, fv, _ in restart_results)
    if global_found:
        print(f"   - Random restarts successfully found the global minimum")
    else:
        print(f"   - Even with random restarts, global minimum wasn't always found")
    
    print(f"   - Starting point significantly affects the final solution")
    print(f"   - Multiple restarts increase chances of finding global optimum")


if __name__ == "__main__":
    print("PRACTICAL 1: Function Minimization")
    print("Objective: f(x) = x² - 4x + 4")
    print("Range: [-10, 10]")
    print("\n" + "-"*50)
    
    # Task 1: Brute Force Method
    print("TASK 1: BRUTE FORCE METHOD")
    bf_x, bf_val = brute()
    print(f'✓ Global minimum found at x = {bf_x}, f(x) = {bf_val}')

    # Task 2: Greedy Hill Climbing
    print("\nTASK 2: GREEDY HILL CLIMBING")
    start = -10
    ghc_x, ghc_val, ghc_path = greedy_hill(start)
    print(f'✓ Starting point: x = {start}')
    print(f'✓ Local minimum found at x = {ghc_x}, f(x) = {ghc_val}')
    print(f'✓ Search path: {" → ".join(map(str, ghc_path))}')

    # Task 4: Random Restart Analysis
    print("\nTASK 4: IMPACT OF DIFFERENT STARTING POINTS")
    starts, ends, paths, restart_results = restart(10)
    print(f'✓ Tested {len(restart_results)} random starting points:')
    for i, (start_x, final_x, final_val, path) in enumerate(restart_results[:5]):
        print(f'  Start {start_x} → End {final_x} (f(x)={final_val}) via {len(path)-1} steps')

    # Task 3: Visualization
    print("\nTASK 3: VISUALIZATION")
    print("✓ Generating plot...")
    plotter((bf_x, bf_val), ghc_path, restart_results)

    # Comparison Analysis
    compare_methods((bf_x, bf_val), (ghc_x, ghc_val, ghc_path), restart_results)