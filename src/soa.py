import numpy as np

class SeagullOptimizer:
    def __init__(self, num_agents=10, max_iter=20, dim=3, bounds=None, seed=42):
        """
        Seagull Optimization Algorithm (SOA).
        Args:
            num_agents: Number of seagulls (population size).
            max_iter: Maximum number of iterations.
            dim: Dimension of the optimization problem.
            bounds: Tuple of (min, max) for each dimension.
        """
        self.num_agents = num_agents
        self.max_iter = max_iter
        self.dim = dim
        self.bounds = bounds if bounds is not None else [(-1.0, 1.0)] * dim
        self.seed = seed
        np.random.seed(seed)
        
        # Initialize population within bounds
        self.agents = np.zeros((self.num_agents, self.dim))
        for d in range(self.dim):
            low, high = self.bounds[d]
            self.agents[:, d] = np.random.uniform(low, high, size=self.num_agents)
            
        self.best_agent = None
        self.best_fitness = float('inf')
        
    def optimize(self, fitness_func):
        """
        Run the SOA optimization loop.
        fitness_func: A function that takes a parameter vector and returns a float (loss).
        """
        fitness_history = []
        
        # Evaluate initial population
        fitness_values = np.zeros(self.num_agents)
        for i in range(self.num_agents):
            fitness_values[i] = fitness_func(self.agents[i])
            if fitness_values[i] < self.best_fitness:
                self.best_fitness = fitness_values[i]
                self.best_agent = np.copy(self.agents[i])
                
        fitness_history.append(self.best_fitness)
        
        # Optimization loop
        for it in range(self.max_iter):
            # 1. Calculate P (collision avoidance factor)
            # frep = 2, linearly decreases to 0
            frep = 2.0
            P = frep - (it * (frep / self.max_iter))
            
            new_agents = np.zeros_like(self.agents)
            
            for i in range(self.num_agents):
                # 2. Collision avoidance
                # C_star = P * current_position
                C_star = P * self.agents[i]
                
                # 3. Move towards best neighbour
                # R = 2 * P^2 * rnd
                rnd = np.random.uniform(0, 1)
                R = 2.0 * (P ** 2) * rnd
                
                # M_star = R * (best_agent - current_position)
                M_star = R * (self.best_agent - self.agents[i])
                
                # D_star = |C_star + M_star|
                D_star = np.abs(C_star + M_star)
                
                # 4. Attacking Prey (Spiral motion behavior)
                # x' = r * cos(theta), y' = r * sin(theta), z' = r * theta
                # theta is randomly in [0, 2*pi]
                theta = np.random.uniform(0, 2 * np.pi)
                # rad = a * e^(b * theta). Let's set a = 1, b = 0.1 for gentle spiral
                a, b = 1.0, 0.1
                rad = a * np.exp(b * theta)
                
                x_prime = rad * np.cos(theta)
                y_prime = rad * np.sin(theta)
                z_prime = rad * theta
                
                # Multi-dimensional update helper
                # Q = x' * y' * z'
                Q = x_prime * y_prime * z_prime
                
                # 5. Update position
                # L_star = (D_star * Q) + best_agent
                # We apply this update element-wise
                new_agents[i] = (D_star * Q) + self.best_agent
                
                # Clip to bounds
                for d in range(self.dim):
                    low, high = self.bounds[d]
                    new_agents[i, d] = np.clip(new_agents[i, d], low, high)
                    
            # Update population and evaluate fitness
            self.agents = new_agents
            for i in range(self.num_agents):
                fit = fitness_func(self.agents[i])
                fitness_values[i] = fit
                if fit < self.best_fitness:
                    self.best_fitness = fit
                    self.best_agent = np.copy(self.agents[i])
                    
            fitness_history.append(self.best_fitness)
            print(f"SOA Iteration {it+1}/{self.max_iter} - Best Loss: {self.best_fitness:.6f}")
            
        return self.best_agent, self.best_fitness, fitness_history

if __name__ == "__main__":
    # Test on Sphere function (minimum at [0, 0, 0] with fitness 0)
    print("Testing Seagull Optimization Algorithm (SOA) on Sphere Function...")
    def sphere(x):
        return np.sum(x**2)
        
    optimizer = SeagullOptimizer(num_agents=15, max_iter=30, dim=3, bounds=[(-5.0, 5.0)]*3)
    best_params, best_fit, history = optimizer.optimize(sphere)
    print("Optimization Complete.")
    print("Best params found:", best_params)
    print("Best fitness value:", best_fit)
