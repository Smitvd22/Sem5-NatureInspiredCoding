import numpy as np

import matplotlib.pyplot as plt

# Set fixed random seed for reproducibility
np.random.seed(42)

# Benchmark Functions
def sphere(x):
    return np.sum(x**2)

def rastrigin(x):
    n = len(x)
    return 10 * n + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))

def ackley(x):
    n = len(x)
    return -20 * np.exp(-0.2 * np.sqrt(np.sum(x**2) / n)) - \
           np.exp(np.sum(np.cos(2 * np.pi * x)) / n) + 20 + np.e

# Standard Random Walk
def random_walk(f, bounds, n_dim=30, n_iter=1000, step_size=0.1):
    x = np.random.uniform(bounds[0], bounds[1], n_dim)
    best = x.copy()
    best_val = f(x)
    history = [best_val]
    for _ in range(n_iter):
        x_new = x + np.random.uniform(-step_size, step_size, n_dim)
        x_new = np.clip(x_new, bounds[0], bounds[1])
        val_new = f(x_new)
        if val_new < best_val:
            best = x_new.copy()
            best_val = val_new
        x = x_new
        history.append(best_val)
    return best, best_val, history

# Adaptive Step-Size Random Walk
def adaptive_random_walk(f, bounds, n_dim=30, n_iter=1000, step_size=0.5, min_step=0.01):
    x = np.random.uniform(bounds[0], bounds[1], n_dim)
    best = x.copy()
    best_val = f(x)
    history = [best_val]
    for i in range(n_iter):
        alpha = (1 - i / n_iter)
        curr_step = max(step_size * alpha, min_step)
        x_new = x + np.random.uniform(-curr_step, curr_step, n_dim)
        x_new = np.clip(x_new, bounds[0], bounds[1])
        val_new = f(x_new)
        if val_new < best_val:
            best = x_new.copy()
            best_val = val_new
        x = x_new
        history.append(best_val)
    return best, best_val, history

# Simulated Annealing (Baseline)
def simulated_annealing(f, bounds, n_dim=30, n_iter=1000, step_size=0.1, T0=1.0, alpha=0.99):
    x = np.random.uniform(bounds[0], bounds[1], n_dim)
    best = x.copy()
    best_val = f(x)
    history = [best_val]
    T = T0
    for _ in range(n_iter):
        x_new = x + np.random.uniform(-step_size, step_size, n_dim)
        x_new = np.clip(x_new, bounds[0], bounds[1])
        val_new = f(x_new)
        if val_new < best_val or np.random.rand() < np.exp((best_val - val_new) / T):
            x = x_new
            if val_new < best_val:
                best = x_new.copy()
                best_val = val_new
        T *= alpha
        history.append(best_val)
    return best, best_val, history

# Multi-objective: Pareto dominance
def dominates(a, b):
    # a,b: iterables of objective values (minimization)
    return all(x <= y for x, y in zip(a, b)) and any(x < y for x, y in zip(a, b))

def pareto_archive(solutions):
    # solutions: iterable of (x, obj) where obj is sequence-like of objectives
    # Returns list of non-dominated (x,obj)
    archive = []
    for sol_x, sol_obj in solutions:
        # if any archive member dominates sol, skip sol
        skip = False
        to_remove_idx = []
        for idx, (ax, aobj) in enumerate(archive):
            if dominates(aobj, sol_obj):
                skip = True
                break
            if dominates(sol_obj, aobj):
                to_remove_idx.append(idx)
        if skip:
            continue
        # remove dominated archived members by index (reverse order)
        for idx in sorted(to_remove_idx, reverse=True):
            archive.pop(idx)
        archive.append((np.copy(sol_x), tuple(sol_obj)))
    return archive

# Multi-objective Random Walk (generalized)
def multiobj_random_walk(f, bounds, n_dim=1, n_iter=1000, step_size=0.1, record_every=1):
    # f: function that returns iterable of objectives (length 2)
    x = np.random.uniform(bounds[0], bounds[1], n_dim)
    sol = (x.copy(), tuple(f(x)))
    archive = [sol]
    archive_sizes = [1]
    # incremental update of archive
    for i in range(1, n_iter+1):
        x_new = x + np.random.uniform(-step_size, step_size, n_dim)
        x_new = np.clip(x_new, bounds[0], bounds[1])
        obj_new = tuple(f(x_new))
        # incremental check against current archive (use indices to remove)
        dominated = False
        to_remove_idx = []
        for idx, (ax, aobj) in enumerate(archive):
            if dominates(aobj, obj_new):
                dominated = True
                break
            if dominates(obj_new, aobj):
                to_remove_idx.append(idx)
        if not dominated:
            for idx in sorted(to_remove_idx, reverse=True):
                archive.pop(idx)
            archive.append((x_new.copy(), obj_new))
        x = x_new
        if i % record_every == 0:
            archive_sizes.append(len(archive))
    return archive, archive_sizes

# Schaffer N.1 (already used)
def schaffer_n1(x):
    return (x[0]**2, (x[0]-2)**2)

# ZDT1 (optional) — expects n_dim >= 2, xi in [0,1]
def zdt1(x):
    x = np.asarray(x)
    f1 = x[0]
    g = 1.0 + 9.0 * np.mean(x[1:]) if len(x) > 1 else 1.0
    f2 = g * (1.0 - np.sqrt(f1 / g))
    return (f1, f2)

# plotting helpers for multi-objective results
def plot_pareto_front(archive, title="Pareto Front", filename=None):
    objs = np.array([obj for _, obj in archive])
    if objs.size == 0:
        return
    f1 = objs[:,0]
    f2 = objs[:,1]
    plt.figure(figsize=(6,5))
    plt.scatter(f1, f2, s=30, c='red')
    plt.xlabel('f1')
    plt.ylabel('f2')
    plt.title(title)
    plt.grid(True)
    if filename:
        plt.savefig(filename, dpi=200)
    plt.show()
    plt.close()

def plot_archive_growth(history, title="Archive Size over Iterations", filename=None):
    plt.figure(figsize=(6,4))
    plt.plot(history, '-o', markersize=3)
    plt.xlabel('Recorded Step')
    plt.ylabel('Archive Size (|Pareto front|)')
    plt.title(title)
    plt.grid(True)
    if filename:
        plt.savefig(filename, dpi=200)
    plt.show()
    plt.close()

# --- Main Experiment ---
n_dim = 30
n_iter = 1000

# Single-objective tests
funcs = [
    ("Sphere", sphere, [-5.12, 5.12]),
    ("Rastrigin", rastrigin, [-5.12, 5.12]),
    ("Ackley", ackley, [-5, 5])
]

results = []
for name, func, bounds in funcs:
    rw_best, rw_val, rw_hist = random_walk(func, bounds, n_dim, n_iter)
    arw_best, arw_val, arw_hist = adaptive_random_walk(func, bounds, n_dim, n_iter)
    sa_best, sa_val, sa_hist = simulated_annealing(func, bounds, n_dim, n_iter)
    results.append((name, rw_val, arw_val, sa_val))
    plt.figure()
    plt.plot(rw_hist, label="RW")
    plt.plot(arw_hist, label="Adaptive RW")
    plt.plot(sa_hist, label="SA")
    plt.title(f"{name} Convergence")
    plt.xlabel("Iteration")
    plt.ylabel("Best Value")
    plt.legend()
    plt.savefig(f"{name}_convergence.png")
    plt.close()

# Multi-objective test (Schaffer N.1)
archive, archive_history = multiobj_random_walk(schaffer_n1, [-10, 10], n_dim=1, n_iter=2000, step_size=0.05, record_every=10)
plot_pareto_front(archive, title="Pareto Front: Schaffer N.1 (RW)", filename="SchafferN1_Pareto.png")
plot_archive_growth(archive_history, title="Schaffer N.1 Archive Growth", filename="SchafferN1_ArchiveGrowth.png")

# Optional: ZDT1 test (set to True to run; may be slower)
run_zdt1 = True
if run_zdt1:
    zdt_dim = 30
    zdt_iters = 2000
    archive_zdt, archive_hist_zdt = multiobj_random_walk(zdt1, [0,1], n_dim=zdt_dim, n_iter=zdt_iters, step_size=0.05, record_every=20)
    plot_pareto_front(archive_zdt, title="Pareto Front: ZDT1 (RW)", filename="ZDT1_Pareto.png")
    plot_archive_growth(archive_hist_zdt, title="ZDT1 Archive Growth", filename="ZDT1_ArchiveGrowth.png")

# Results Table
print("Function\tRW\tAdaptive RW\tSA")
for name, rw_val, arw_val, sa_val in results:
    print(f"{name}\t{rw_val:.4f}\t{arw_val:.4f}\t{sa_val:.4f}")

# --- Method Descriptions ---
"""
RW: Random Walk explores the search space by making random moves of fixed/adaptive step size.
SA: Simulated Annealing accepts worse solutions probabilistically, allowing escape from local minima.
Pareto archive maintains non-dominated solutions for multi-objective optimization.
"""

# End of file