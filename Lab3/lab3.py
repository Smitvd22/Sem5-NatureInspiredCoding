import numpy as np

import matplotlib.pyplot as plt

# Benchmark functions
def sphere(x):
    return np.sum(x ** 2)

def rastrigin(x):
    return 10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x))

def rosenbrock(x):
    return np.sum(100 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2)

# PSO core
class PSO:
    # modified signature: add topology and ring_k
    def __init__(self, func, dim, pop_size=30, iters=300, c1=1.5, c2=1.5,
                 wmax=0.9, wmin=0.4, bounds=None, inertia_weight=True,
                 constriction=False, chi=0.729, topology='global', ring_k=1):
        self.func = func
        self.dim = dim
        self.pop_size = pop_size
        self.iters = iters
        self.c1 = c1
        self.c2 = c2
        self.wmax = wmax
        self.wmin = wmin
        self.bounds = bounds
        self.inertia_weight = inertia_weight
        # New: constriction factor support
        self.constriction = constriction
        self.chi = chi
        # New: topology support ('global' or 'ring')
        self.topology = topology
        self.ring_k = ring_k  # neighbor radius; ring_k=1 gives 3-neighbor ring
        self.vmax = 0.4 * (bounds[1] - bounds[0])
        self.init_swarm()

    def init_swarm(self):
        self.X = np.random.uniform(self.bounds[0], self.bounds[1], (self.pop_size, self.dim))
        self.V = np.random.uniform(-self.vmax, self.vmax, (self.pop_size, self.dim))
        self.pbest = self.X.copy()
        self.pbest_val = np.array([self.func(x) for x in self.X])
        self.gbest = self.pbest[np.argmin(self.pbest_val)]
        self.gbest_val = np.min(self.pbest_val)

    def optimize(self):
        curve = []
        for t in range(self.iters):
            # compute per-particle neighborhood best if ring topology
            if self.topology == 'ring':
                lbest = np.empty_like(self.X)
                k = self.ring_k
                for i in range(self.pop_size):
                    # neighborhood indices on ring
                    idx = np.arange(i - k, i + k + 1) % self.pop_size
                    # pick best pbest among neighbors
                    best_rel = np.argmin(self.pbest_val[idx])
                    lbest[i] = self.pbest[idx[best_rel]]
                target = lbest  # per-particle best to use in update
            else:
                # global best broadcasted to all particles
                target = np.tile(self.gbest, (self.pop_size, 1))

            # random factors
            r1 = np.random.rand(self.pop_size, self.dim)
            r2 = np.random.rand(self.pop_size, self.dim)

            if self.constriction:
                # Constriction factor PSO velocity update, using per-particle target when ring used
                self.V = (self.chi * (self.V +
                                      self.c1 * r1 * (self.pbest - self.X) +
                                      self.c2 * r2 * (target - self.X)))
            else:
                if self.inertia_weight:
                    w = self.wmax - ((self.wmax - self.wmin) * t / self.iters)
                else:
                    w = 1.0
                self.V = (w * self.V +
                          self.c1 * r1 * (self.pbest - self.X) +
                          self.c2 * r2 * (target - self.X))
            self.V = np.clip(self.V, -self.vmax, self.vmax)
            self.X = self.X + self.V
            self.X = np.clip(self.X, self.bounds[0], self.bounds[1])
            fitness = np.array([self.func(x) for x in self.X])
            mask = fitness < self.pbest_val
            self.pbest[mask] = self.X[mask]
            self.pbest_val[mask] = fitness[mask]
            if np.min(fitness) < self.gbest_val:
                self.gbest = self.X[np.argmin(fitness)]
                self.gbest_val = np.min(fitness)
            curve.append(self.gbest_val)
        return curve

# Main experiment
def run_experiment():
    dim = 30
    pop_size = 30
    iters = 300
    bounds_sphere = [-5.12, 5.12]
    bounds_rastrigin = [-5.12, 5.12]
    bounds_rosen = [-2.0, 2.0]  # reasonable bounds for Rosenbrock test

    # Standard PSO (no inertia weight)
    pso_std_sphere = PSO(sphere, dim, pop_size, iters, bounds=bounds_sphere, inertia_weight=False)
    curve_std_sphere = pso_std_sphere.optimize()

    pso_std_rastrigin = PSO(rastrigin, dim, pop_size, iters, bounds=bounds_rastrigin, inertia_weight=False)
    curve_std_rastrigin = pso_std_rastrigin.optimize()

    # Inertia Weight PSO
    pso_inertia_sphere = PSO(sphere, dim, pop_size, iters, bounds=bounds_sphere, inertia_weight=True)
    curve_inertia_sphere = pso_inertia_sphere.optimize()

    pso_inertia_rastrigin = PSO(rastrigin, dim, pop_size, iters, bounds=bounds_rastrigin, inertia_weight=True)
    curve_inertia_rastrigin = pso_inertia_rastrigin.optimize()

    # Part B (chosen previously): Constriction Factor PSO on Rastrigin (χ=0.729, c1=c2=2.05)
    pso_constr_rastrigin = PSO(rastrigin, dim, pop_size, iters,
                               c1=2.05, c2=2.05, constriction=True, chi=0.729,
                               bounds=bounds_rastrigin, inertia_weight=False)
    curve_constr_rastrigin = pso_constr_rastrigin.optimize()

    # NEW: Rosenbrock Test (Standard vs Inertia on Rosenbrock 30D)
    pso_std_rosen = PSO(rosenbrock, dim, pop_size, iters, bounds=bounds_rosen, inertia_weight=False)
    curve_std_rosen = pso_std_rosen.optimize()

    pso_inertia_rosen = PSO(rosenbrock, dim, pop_size, iters, bounds=bounds_rosen, inertia_weight=True)
    curve_inertia_rosen = pso_inertia_rosen.optimize()

    # NEW: Ring-Topology PSO (3-neighbor ring -> ring_k=1) on Rastrigin
    pso_ring_rastrigin = PSO(rastrigin, dim, pop_size, iters, c1=1.5, c2=1.5,
                             bounds=bounds_rastrigin, inertia_weight=True,
                             topology='ring', ring_k=1)
    curve_ring_rastrigin = pso_ring_rastrigin.optimize()

    # Plotting Standard vs Inertia (Sphere & Rastrigin)
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(curve_std_sphere, label='Standard PSO')
    plt.plot(curve_inertia_sphere, label='Inertia Weight PSO')
    plt.title('Sphere Function (30D)')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.plot(curve_std_rastrigin, label='Standard PSO')
    plt.plot(curve_inertia_rastrigin, label='Inertia Weight PSO')
    plt.title('Rastrigin Function (30D)')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.legend()
    plt.grid()

    plt.tight_layout()
    plt.show()

    # Plot Inertia vs Constriction on Rastrigin (30D)
    plt.figure(figsize=(6, 4))
    plt.plot(curve_inertia_rastrigin, label='Inertia Weight PSO (30D)')
    plt.plot(curve_constr_rastrigin, label='Constriction PSO χ=0.729 (30D)')
    plt.title('Rastrigin Function: Inertia vs Constriction (30D)')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # NEW: Compare Inertia, Constriction, and Ring on Rastrigin (30D)
    plt.figure(figsize=(7, 4))
    plt.plot(curve_inertia_rastrigin, label='Inertia Weight PSO')
    plt.plot(curve_constr_rastrigin, label='Constriction PSO (χ=0.729)')
    plt.plot(curve_ring_rastrigin, label='Ring-Topology PSO (3-neighbor)')
    plt.title('Rastrigin: Inertia vs Constriction vs Ring (30D)')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.yscale('log' if np.min(curve_inertia_rastrigin) > 0 else 'linear')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # NEW: Rosenbrock plot (Standard vs Inertia)
    plt.figure(figsize=(6, 4))
    plt.plot(curve_std_rosen, label='Standard PSO (Rosenbrock 30D)')
    plt.plot(curve_inertia_rosen, label='Inertia Weight PSO (Rosenbrock 30D)')
    plt.title('Rosenbrock Function: Standard vs Inertia (30D)')
    plt.xlabel('Iteration')
    plt.ylabel('Best Fitness')
    plt.yscale('log')
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.show()

    # Bonus (optional): run chosen Constriction PSO on Sphere and Rastrigin in 100D and compare
    run_bonus = True  # set False to skip the 100D bonus runs
    if run_bonus:
        dim100 = 100
        bounds_sphere100 = [-5.12, 5.12]
        bounds_rastrigin100 = [-5.12, 5.12]

        pso_constr_sphere_30 = PSO(sphere, 30, pop_size, iters, c1=2.05, c2=2.05,
                                   constriction=True, chi=0.729, bounds=bounds_sphere, inertia_weight=False)
        curve_constr_sphere_30 = pso_constr_sphere_30.optimize()

        pso_constr_sphere_100 = PSO(sphere, dim100, pop_size, iters, c1=2.05, c2=2.05,
                                    constriction=True, chi=0.729, bounds=bounds_sphere100, inertia_weight=False)
        curve_constr_sphere_100 = pso_constr_sphere_100.optimize()

        plt.figure(figsize=(6,4))
        plt.plot(curve_constr_sphere_30, label='Constriction PSO (Sphere, 30D)')
        plt.plot(curve_constr_sphere_100, label='Constriction PSO (Sphere, 100D)')
        plt.title('Constriction PSO on Sphere: 30D vs 100D')
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness')
        plt.yscale('log')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

        pso_constr_rastrigin_30 = PSO(rastrigin, 30, pop_size, iters, c1=2.05, c2=2.05,
                                      constriction=True, chi=0.729, bounds=bounds_rastrigin, inertia_weight=False)
        curve_constr_rastrigin_30 = pso_constr_rastrigin_30.optimize()

        pso_constr_rastrigin_100 = PSO(rastrigin, dim100, pop_size, iters, c1=2.05, c2=2.05,
                                       constriction=True, chi=0.729, bounds=bounds_rastrigin100, inertia_weight=False)
        curve_constr_rastrigin_100 = pso_constr_rastrigin_100.optimize()

        plt.figure(figsize=(6,4))
        plt.plot(curve_constr_rastrigin_30, label='Constriction PSO (Rastrigin, 30D)')
        plt.plot(curve_constr_rastrigin_100, label='Constriction PSO (Rastrigin, 100D)')
        plt.title('Constriction PSO on Rastrigin: 30D vs 100D')
        plt.xlabel('Iteration')
        plt.ylabel('Best Fitness')
        plt.yscale('log')
        plt.legend()
        plt.grid()
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    run_experiment()