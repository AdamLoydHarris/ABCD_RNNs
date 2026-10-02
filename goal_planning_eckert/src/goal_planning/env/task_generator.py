# -*- coding: utf-8 -*-
"""
Created on Fri Jan 30 13:18:44 2026

@author: annae

Main functionality: Generate ABCD sequences

this is the grid we are working with

    
0 -- 1 -- 2
|    |    |
3 -- 4 -- 5
|    |    |
6 -- 7 -- 8


With the task generator, we create K different ABCD loops within that grid. 

"""
import numpy as np
import itertools
import matplotlib.pyplot as plt

class TaskGenerator: 
    """Generate task configurations for ABCD task"""
    
    def __init__(self, grid_size = 3, num_subgoals =  4):
        """
        grid_size : int
            side of grid length (default: 3, 3x3 grid)
        num_subgoals : int
            num of goals per task (default: 4 for ABCD task)        
        """
        
        self.grid_size = grid_size
        self.num_subgoals = num_subgoals
        self.num_locations = grid_size ** 2
        
        # generate grid coords
        side = np.arange(grid_size)
        self.grid_coords = np.array(list(itertools.product(side, side)))
        
        self.distance_matrix = self._compute_distance_matrix()
        
    def _compute_distance_matrix(self): 
        """Compute pairwise distances btw. grid locations"""
        """
        - orthogonal moves: distance 1
        - diagonal moves : distance 2
        """
        
        n = len(self.grid_coords)
        dist_mat = np.zeros((n, n), dtype=int)
    
        for i in range(n):
            for j in range(n):
                dx = abs(self.grid_coords[i, 0] - self.grid_coords[j, 0])
                dy = abs(self.grid_coords[i, 1] - self.grid_coords[j, 1])
    
                # orthogonal = 1, diagonal = 2
                dist_mat[i, j] = 2 * min(dx, dy) + abs(dx - dy)
    
        return dist_mat
    
    def generate_random_task(self, seed = None):
        """
        Generate 1 random ABCD configuration.
        
        Param: seed : int, optional random seed for reproducibility
        Returns np.ndarray of goal locations [A, B, C, D]
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Sample unique random locations for each sub-goal
        goals = np.random.choice(
            self.num_locations, 
            size=self.num_subgoals, 
            replace=False
        )
        
        return goals
        
    def generate_task_set(self, num_tasks = 40, min_distance = None, seed = None):
        """
        Generate a set of num_task task configurations.
        Parameters: 
        num_tasks : int, numbers of tasks that you want
        min_distance : int, optional; min distance between goals (difficulty control)
        seed : int, optional
            
        Returns dict[int, np.ndarray]; Dict mapping task_id -> array of ABCD goal locations
            
        """
        if seed is not None:
            np.random.seed(seed)
        
        task_dict = {}
        
        for task_id in range(num_tasks):
            attempts = 0
            max_attempts = 1000
            
            while attempts < max_attempts:
                goals = self.generate_random_task()
                
                # Check minimum distance constraint if specified
                if min_distance is not None:
                    distances = [self.distance_matrix[goals[i], goals[i+1]] for i in range(len(goals) - 1)]
                    
                    if min(distances) < min_distance:
                        attempts += 1
                        continue
                
                task_dict[task_id] = goals
                break
            
            if attempts >= max_attempts:
                raise ValueError(
                    f"Could not generate task {task_id} with min_distance={min_distance}"
                )
        
        return task_dict
    
    def generate_balanced_task_set(self,num_tasks = 40, seed = None) :
            """
            Generate task set with balanced coverage of locations.
            Ensures each location appears roughly equally often across tasks.
            
            Parameters and returns as in generate_task_set
                
            """
            if seed is not None:
                np.random.seed(seed)
            
            task_dict = {}
            location_counts = np.zeros(self.num_locations)
            
            for task_id in range(num_tasks):
                # Find underrepresented locations
                min_count = location_counts.min()
                underrep = np.where(location_counts == min_count)[0]
                
                # Sample goals, favoring underrepresented locations
                goals = []
                available = list(range(self.num_locations))
                
                for _ in range(self.num_subgoals):
                    candidates = [loc for loc in available if loc in underrep]
                    if not candidates:
                        candidates = available
                    
                    goal = np.random.choice(candidates)
                    goals.append(goal)
                    available.remove(goal)
                    
                    # Update counts
                    location_counts[goal] += 1
                    underrep = np.where(location_counts == location_counts.min())[0]
                
                task_dict[task_id] = np.array(goals)
            
            return task_dict
    
    
    def visualize_task(self, goals, title = "ABCD Configuration"):
        """
        Visualize a task configuration on the grid.
        goals : Array of goal locations
        title : Plot title
        """
        
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        
        # grid with location number 0-9
        for i in range(self.num_locations):
            coord = self.grid_coords[i]
            ax.plot(coord[0], coord[1], 'o', markersize=20, color='lightgray')
            ax.text(coord[0], coord[1], str(i), ha='center', va='center', fontsize=10)
        
        # draw colorful nodes for the goals
        labels = ['A', 'B', 'C', 'D']
        colors = ['red', 'blue', 'green', 'orange']
        
        for idx, goal_loc in enumerate(goals):
            coord = self.grid_coords[goal_loc]
            ax.plot(coord[0], coord[1], 'o', markersize=30, 
                   color=colors[idx % len(colors)], alpha=0.7)
            ax.text(coord[0], coord[1], labels[idx], 
                   ha='center', va='center', fontsize=14, fontweight='bold')
        
        # arrows between goals
        for i in range(len(goals) - 1):
            start = self.grid_coords[goals[i]]
            end = self.grid_coords[goals[i+1]]
            ax.annotate('', xy=end, xytext=start,
                       arrowprops=dict(arrowstyle='->', lw=2, color='black', alpha=0.5))
            
        # final arrow back to A
        start = self.grid_coords[goals[-1]]
        end = self.grid_coords[goals[0]]
        ax.annotate('', xy=end, xytext=start,
                    arrowprops=dict(arrowstyle='->', lw=2, color='green', alpha=0.5))
        
        
        ax.set_xlim(-0.5, self.grid_size - 0.5)
        ax.set_ylim(-0.5, self.grid_size - 0.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.set_title(title)
        ax.set_xlabel('X coordinate', fontsize=15)
        ax.set_ylabel('Y coordinate', fontsize=15)
        plt.tight_layout()
        return fig
    
    
    def check_location_distribution(self, tasks): 
        """Check that all locations were sampled roughly equally often
        in an existing task set of for K ABCD tasks
        
        Param: tasks (dict)
        Returns: nothing. Just prints diagnostics
        """
        # Show statistics
        print("\n" + "="*60)
        print("Task set statistics:")
        print("="*60)
        
        all_goals = np.concatenate([tasks[i] for i in range(len(tasks))])
        unique, counts = np.unique(all_goals, return_counts=True)
        
        print(f"Location usage across {len(tasks)} tasks:")
        for loc, count in zip(unique, counts):
            print(f"  Location {loc}: used {count} times")
            
        return 

if __name__ == "__main__":
    
    # Check here for example usage of TaskGenerator. 
    
    # initialize instance of TaskGenerator class...
    gen = TaskGenerator(grid_size=3, num_subgoals=4)
    
    # random task set
    tasks = gen.generate_task_set(num_tasks = 40, seed = 42)
    gen.check_location_distribution(tasks)
    
    # balanced task set
    balanced_tasks = gen.generate_balanced_task_set(num_tasks = 40, seed = 42)
    gen.check_location_distribution(balanced_tasks)
    
    
    




