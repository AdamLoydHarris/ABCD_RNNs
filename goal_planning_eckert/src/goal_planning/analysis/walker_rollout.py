
# -*- coding: utf-8 -*-
import numpy as np
from collections import deque

# TODO finish import later... 
from goal_planning.env.grid_environment import GridWorldEnv
from goal_planning.utils import load_model

def rollout_with_policy(model, env, goal_sequence, window_size=25, max_steps=500,
                         num_locations=9, num_goals=4):
    action_names = ['up', 'down', 'right', 'left']
    obs = env.reset(goal_sequence)

    loc_buf  = deque([np.zeros(num_locations)] * window_size, maxlen=window_size)
    rew_buf  = deque([0] * window_size, maxlen=window_size)
    goal_buf = deque([np.zeros(num_goals)] * window_size, maxlen=window_size)

    trajectory = []
    for _ in range(max_steps):
        loc_buf.append(np.eye(num_locations)[obs['location']])
        rew_buf.append(0)
        goal_buf.append(np.eye(num_goals)[obs['goal_idx']])

        x_main = np.hstack([np.array(loc_buf), np.array(rew_buf)[:, None]])[None]
        x_goal = np.array(goal_buf)[None]

        _, _, action_probs = model([x_main, x_goal], training=False)
        action = action_names[np.argmax(action_probs[0])]

        obs, reward, done, info = env.step(action)
        rew_buf[-1] = int(reward)
        trajectory.append((obs['location'], action, reward))

        if done:
            break
    return trajectory


if __name__ == '__main__': 

    """
    Load the model 
    Load the env
    Check the agents actions make sense
    """