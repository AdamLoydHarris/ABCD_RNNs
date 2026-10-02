# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Vectorised maze environment for ABCD-style loop tasks.

This is the maze the mice run: 9 nodes plus the 12 edges between them (21 places),
or the 8-node version without node 9 (18 places). One step moves the agent from a
node onto an edge, or from an edge onto the next node, so a node-to-node move takes 2 steps.

    1 -- 2 -- 3
    |    |    |
    4 -- 5 -- 6
    |    |    |
    7 -- 8 -- 9

- actions are chosen at nodes only: up, down, right, left (same order as GridWorldEnv)
- on an edge the agent keeps going the way it entered, whatever action it picks
- walking into a wall leaves the agent where it is
- reward 1 on arriving at the current goal (not for staying on it), which then advances
  to the next goal (mod period)
- oracle_actions ports GridWorldEnv.get_policy_action (goal_planning_eckert) to this maze
"""
# %%
import numpy as np
from collections import deque

ACTIONS = np.array([[-1, 0], [1, 0], [0, 1], [0, -1]])  # up, down, right, left
MAZES = {'full': (), '8node': (9,)}


def build_maze(name='full'):
    """
    Places on a 5x5 lattice: nodes at (even, even), edges halfway between neighbouring nodes.
    Places are indexed nodes first (in node order), then edges.

    Returns dict with
        nodes        : list of node ids (1-9) present
        coords       : (n_places, 2) lattice coordinates
        n_nodes      : number of nodes; places < n_nodes are nodes
        node_place   : dict node id -> place index
        next_place   : (n_places, 4) where each action takes you (same place if blocked)
        dist         : (n_places, n_places) shortest path length in steps
    """
    nodes = [n for n in range(1, 10) if n not in MAZES[name]]
    node_rc = [(2 * ((n - 1) // 3), 2 * ((n - 1) % 3)) for n in nodes]

    edge_rc = []
    for i, (ra, ca) in enumerate(node_rc):
        for rb, cb in node_rc[i + 1:]:
            if abs(ra - rb) + abs(ca - cb) == 2:
                edge_rc.append(((ra + rb) // 2, (ca + cb) // 2))

    coords = np.array(node_rc + edge_rc)
    lookup = {tuple(rc): p for p, rc in enumerate(coords)}
    next_place = np.array([[lookup.get(tuple(rc + a), p) for a in ACTIONS]
                           for p, rc in enumerate(coords)])

    # breadth-first search from every place
    n_places = len(coords)
    dist = np.full((n_places, n_places), -1)
    for source in range(n_places):
        dist[source, source] = 0
        queue = deque([source])
        while queue:
            p = queue.popleft()
            for q in next_place[p]:
                if dist[source, q] < 0:
                    dist[source, q] = dist[source, p] + 1
                    queue.append(q)

    return {'name': name, 'nodes': nodes, 'coords': coords, 'n_nodes': len(nodes),
            'n_places': n_places, 'node_place': {n: p for p, n in enumerate(nodes)},
            'next_place': next_place, 'dist': dist}


class MazeEnv:
    """
    n_envs episodes of the loop task, stepped in lockstep.
    Goals are place indices; each env has its own goal sequence and period.
    """

    def __init__(self, maze, n_envs, seed=0):
        self.maze = maze
        self.n_envs = n_envs
        self.rng = np.random.default_rng(seed)
        self.envs = np.arange(n_envs)

    def reset(self, goals, periods):
        """
        goals   : (n_envs, max_period) goal places A, B, C.. padded with -1
        periods : (n_envs,) number of goals in each loop
        Start at a random node that is not a goal, heading for A. Returns current places.
        """
        self.goals = goals
        self.periods = periods
        self.goal_idx = np.zeros(self.n_envs, dtype=int)
        self.heading = np.zeros(self.n_envs, dtype=int)

        n_nodes = self.maze['n_nodes']
        self.place = np.array([self.rng.choice(np.setdiff1d(np.arange(n_nodes), g))
                               for g in goals])
        return self.place

    def at_node(self):
        """(n_envs,) bool, True where the agent gets to choose an action"""
        return self.place < self.maze['n_nodes']

    def current_goal(self):
        return self.goals[self.envs, self.goal_idx]

    def step(self, actions):
        """
        actions : (n_envs,) action indices; ignored on edges.
        Returns new places, rewards (n_envs,) and the actions actually taken.
        """
        actions = np.where(self.at_node(), actions, self.heading)
        previous = self.place
        self.place = self.maze['next_place'][self.place, actions]
        self.heading = actions

        # reward on arrival only: bumping into a wall while on the goal pays nothing
        arrived = self.place != previous
        reward = (arrived & (self.place == self.current_goal())).astype(float)
        self.goal_idx = np.where(reward > 0, (self.goal_idx + 1) % self.periods, self.goal_idx)

        return self.place, reward, actions

    def oracle_actions(self, noise_level=6):
        """
        GridWorldEnv.get_policy_action for every env: move towards the current goal along a
        shortest path, ties broken at random, a random action 1/noise_level of the time.
        noise_level=0 gives the noiseless oracle.
        """
        maze = self.maze
        d = maze['dist'][maze['next_place'][self.place], self.current_goal()[:, None]]
        best = d == d.min(axis=1, keepdims=True)
        action = np.argmax(best * self.rng.random(best.shape), axis=1)

        if noise_level:
            explore = self.rng.integers(noise_level, size=self.n_envs) == 0
            action = np.where(explore, self.rng.integers(4, size=self.n_envs), action)

        return action


class BeliefOracle:
    """
    Teacher that knows only what the agent could know: the goals found so far in this episode
    and the set of possible periods, not the loop itself.
    - target place known        -> shortest path to it (ties at random)
    - otherwise                 -> nearest node not visited since the last reward and not a found goal
    - after the n-th new goal, if n is a possible period, try A first: reward at A fixes the
      period, no reward means the loop is longer and the search goes on
    Call reset(env) after env.reset, actions(env) before env.step and update(env, reward) after.
    """

    def __init__(self, possible_periods):
        self.possible_periods = set(possible_periods)

    def reset(self, env):
        self.found = [[] for _ in env.envs]          # goal places in the order found
        self.period = [None for _ in env.envs]
        self.n_rewards = np.zeros(env.n_envs, dtype=int)
        self.tried_A = np.zeros(env.n_envs, dtype=bool)
        self.visited = [{p} for p in env.place]

    def target(self, b):
        """Place the teacher is heading for in env b, or None when it has to search"""
        found, period = self.found[b], self.period[b]
        if period is not None:
            return found[self.n_rewards[b] % period]
        n = len(found)
        if n and n in self.possible_periods and (n == max(self.possible_periods) or not self.tried_A[b]):
            return found[0]
        return None

    def actions(self, env):
        maze = env.maze
        actions = np.zeros(env.n_envs, dtype=int)
        for b in env.envs:
            target = self.target(b)
            if target is None:
                targets = [p for p in range(maze['n_nodes'])
                           if p not in self.visited[b] and p not in self.found[b]]
            else:
                targets = [target]
            d = maze['dist'][maze['next_place'][env.place[b]]][:, targets].min(axis=1)
            actions[b] = env.rng.choice(np.flatnonzero(d == d.min()))
        return actions

    def update(self, env, reward):
        for b in env.envs:
            place = env.place[b]
            if reward[b]:
                self.n_rewards[b] += 1
                if self.period[b] is None:
                    if self.found[b] and place == self.found[b][0]:
                        self.period[b] = len(self.found[b])   # A again: loop closed
                    else:
                        self.found[b].append(place)
                self.tried_A[b] = False
                self.visited[b] = {place}
            else:
                self.visited[b].add(place)
                if self.found[b] and place == self.found[b][0] and self.period[b] is None:
                    self.tried_A[b] = True                    # A unrewarded: loop is longer


# %%
if __name__ == '__main__':

    for name in MAZES:
        maze = build_maze(name)
        print(f"{name}: {maze['n_nodes']} nodes, {maze['n_places']} places, "
              f"max distance {maze['dist'].max()} steps")

    # one noiseless oracle episode on ABCD = nodes 1, 9, 3, 7
    maze = build_maze('full')
    env = MazeEnv(maze, n_envs=1)
    goals = np.array([[maze['node_place'][n] for n in (1, 9, 3, 7)]])
    env.reset(goals, periods=np.array([4]))
    rewards = sum(env.step(env.oracle_actions(noise_level=0))[1][0] for _ in range(100))
    print(f'noiseless oracle, loop of 24 steps: {rewards:.0f} rewards in 100 steps')
