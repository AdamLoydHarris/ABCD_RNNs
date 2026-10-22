# -*- coding: utf-8 -*-
"""
Created on Tue Sep 29 2026

@author: aharris

Train a recurrent agent on a loop task with advantage actor-critic (A2C).

- n_envs episodes run in lockstep, each a loop drawn from the task level's training loops
- the hidden state is carried across rollouts within an episode (gradients stop between
  rollouts) and reset at episode start; the episode end is a time limit, so returns bootstrap
- with --bptt > --rollout_len, updates still come every rollout, but each update reruns the last
  bptt steps from a stored state so gradients reach further back (act_chunk, windowed_loss)
- policy and entropy terms only count steps where the agent chose, i.e. at nodes
- held-out loops are scored every eval_every steps; history goes to history.json

Example:
    python train_a2c.py --condition C1 --cell lstm --level new --seed 0 --total_steps 2e7
"""
# %%
import argparse, json, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Categorical

from taskspace_rnns.maze_env import build_maze, MazeEnv
from taskspace_rnns.tasks import CONDITIONS, make_task_set, sample_tasks
from taskspace_rnns.agents import build_agent, input_size, make_input
from taskspace_rnns.evaluate import run_episodes, score_agent, oracle_reward_per_100
from taskspace_rnns import utils
from taskspace_rnns.utils import return_paths


def a2c_loss(logps, entropies, values, rewards, next_value, at_node, args):
    """
    Actor-critic loss with generalised advantage estimation.
    All inputs are (T, n_envs) tensors except next_value (n_envs,).
    """
    with torch.no_grad():
        advantages = torch.zeros_like(rewards)
        running, v_next = 0.0, next_value
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + args.gamma * v_next - values[t]
            running = delta + args.gamma * args.gae_lambda * running
            advantages[t] = running
            v_next = values[t]
        returns = advantages + values
        chose = at_node.float()
        adv = (advantages - advantages[at_node].mean()) / (advantages[at_node].std() + 1e-8)

    policy_loss = -(logps * adv * chose).sum() / chose.sum()
    value_loss = 0.5 * ((returns - values) ** 2).mean()
    entropy = (entropies * chose).sum() / chose.sum()
    return policy_loss + args.value_coef * value_loss - args.entropy * entropy


def act_chunk(agent, env, maze, state, place, reward, action, goal_input_size, args, device):
    """
    Act for one rollout without gradients, keeping what a rerun needs: the start state, inputs,
    chosen actions, choice mask, rewards and (leaky cell) the training noise drawn.
    Returns the chunk and the carried state, place, reward, action.
    """
    chunk = {'start': state.detach(), 'x': [], 'chosen': [], 'at_node': [], 'reward': []}
    noisy = hasattr(agent.cell, 'recording')
    if noisy:
        agent.cell.recording = []
    with torch.no_grad():
        for t in range(args.rollout_len):
            x = make_input(maze, place, reward, action, env.goal_idx, goal_input_size).to(device)
            out, h, state = agent.step(x, state)
            chosen = Categorical(logits=out['policy']).sample()
            chunk['at_node'].append(torch.as_tensor(env.at_node(), device=device))
            place, reward, action = env.step(chosen.cpu().numpy())
            chunk['x'].append(x)
            chunk['chosen'].append(chosen)
            chunk['reward'].append(torch.as_tensor(reward - args.step_cost, dtype=torch.float32, device=device))
    if noisy:
        chunk['noise'], agent.cell.recording = agent.cell.recording, None
    return chunk, state, place, reward, action


def windowed_loss(agent, chunks, next_value, args):
    """
    Rerun the window (the chunks of this episode, oldest first) with gradients from the oldest
    chunk's start state, and return the A2C loss on the newest chunk only. Gradients reach back
    through every chunk of the window. Older chunks acted with weights one update older.
    """
    if hasattr(agent.cell, 'replay'):
        agent.cell.replay = [n for c in chunks for n in c['noise']]
    state = chunks[0]['start']
    for c in chunks[:-1]:                     # older chunks: carry the state, with gradients
        for x in c['x']:
            state = agent.step(x, state)[2]
    newest = chunks[-1]
    r = {k: [] for k in ['logp', 'entropy', 'value', 'h']}
    for x, chosen in zip(newest['x'], newest['chosen']):
        # built step by step in the same order as the plain loop, so gradients sum identically
        out, h, state = agent.step(x, state)
        policy = Categorical(logits=out['policy'])
        policy.probs        # sampling builds this in the plain loop; same graph, same gradient sums
        r['logp'].append(policy.log_prob(chosen))
        r['entropy'].append(policy.entropy())
        r['value'].append(out['value'].squeeze(1))
        r['h'].append(h)
    r = {k: torch.stack(v) for k, v in r.items()}
    loss = a2c_loss(r['logp'], r['entropy'], r['value'], torch.stack(newest['reward']), next_value,
                    torch.stack(newest['at_node']), args)
    if args.activity_l2:
        loss = loss + args.activity_l2 * (r['h'] ** 2).mean()
    return loss


def score_split(agent, env, task_set, split, maze, args, goal_input_size):
    """Score n_eval fresh episodes on 'train' or 'test' loops (policy sampled, no slip)"""
    goals, periods = sample_tasks(task_set, split, env.n_envs, maze, env.rng)
    record = run_episodes(agent, env, goals, periods, args.episode_len, goal_input_size)
    return score_agent(record, maze)


def train(args, out_dir=None, force_window=False):
    """Returns agent, history, oracle ceiling. With out_dir, every evaluation also writes
    checkpoints/step_<n>.pt and appends a line to history.jsonl (nothing is overwritten).
    With args.resume, training continues from the latest checkpoint in out_dir, if any.
    force_window runs the windowed path even when bptt == rollout_len (equivalence tests only)."""
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    rng = np.random.default_rng(args.seed)

    cond = CONDITIONS[args.condition]
    maze = build_maze(cond['maze'])
    task_set = make_task_set(maze, cond['periods'], args.level)
    goal_input_size = max(cond['periods']) if cond['goal_input'] else 0

    device = torch.device(args.device)
    agent = build_agent(args.cell, input_size(maze, goal_input_size), 'rl', args.n_hidden).to(device)
    if args.init_from:
        init_weights(agent, args.init_from)
    if args.bptt % args.rollout_len:
        raise ValueError('bptt must be a multiple of rollout_len')
    windowed = force_window or args.bptt > args.rollout_len
    optimiser = torch.optim.Adam(agent.parameters(), lr=args.lr)
    env = MazeEnv(maze, args.n_envs, seed=args.seed)
    eval_env = MazeEnv(maze, args.n_eval, seed=args.seed + 10_000)

    goals, periods = sample_tasks(task_set, 'test', args.n_eval, maze, eval_env.rng)
    ceiling = oracle_reward_per_100(eval_env, goals, periods, args.episode_len)
    print(f'noiseless oracle on held-out loops: {ceiling:.1f} rewards per 100 steps')

    schedule = eval_schedule(args.total_steps, args.eval_every, args.early_evals)
    history, steps, minutes_before = [], 0, 0.0
    latest = latest_checkpoint(out_dir) if args.resume and out_dir is not None else None
    if latest is not None:
        agent.load_state_dict(latest['state_dict'])
        optimiser.load_state_dict(latest['optimiser'])
        steps, minutes_before = latest['steps'], latest['minutes']
        restore_rngs(latest['rngs'], rng, env, eval_env)
        history = load_history_rows(out_dir, up_to_steps=steps)
        print(f'resumed from {steps:,} steps')
    t_start = time.time()

    def evaluate_here():
        """Score train and held-out loops; with out_dir, checkpoint and log the row"""
        row = {'steps': steps, 'minutes': minutes_before + (time.time() - t_start) / 60,
               'train': score_split(agent, eval_env, task_set, 'train', maze, args, goal_input_size),
               'test': score_split(agent, eval_env, task_set, 'test', maze, args, goal_input_size)}
        history.append(row)
        if out_dir is not None:
            # everything a resume needs; episodes restart here, so no env or hidden state
            save_checkpoint(agent, args, out_dir / 'checkpoints' / f'step_{steps:011d}.pt',
                            {'optimiser': optimiser.state_dict(), 'steps': steps,
                             'minutes': row['minutes'], 'rngs': rng_states(rng, env, eval_env)})
            with open(out_dir / 'history.jsonl', 'a') as f:
                f.write(json.dumps(row) + '\n')
        test = row['test']
        print(f"{steps:>11,} steps {row['minutes']:6.1f} min | reward/100 train "
              f"{row['train']['reward_per_100']:5.2f} held-out {test['reward_per_100']:5.2f} | "
              f"held-out known legs shortest {test['known_shortest']:.2f}, "
              f"closure {test['closure_shortest']:.2f} vs search {test['matched_search_shortest']:.2f} "
              f"(p={test['closure_p']:.3f}), gate {test['gate']}", flush=True)

    if steps == 0:
        evaluate_here()                     # the untrained weights: the untrained baseline
    # recomputed rather than loaded, so a resumed run follows its own (possibly longer) schedule
    next_eval = next_point(schedule, steps)

    while steps < args.total_steps:

        # new episode for every env
        goals, periods = sample_tasks(task_set, 'train', args.n_envs, maze, rng)
        place = env.reset(goals, periods)
        state = agent.init_state(args.n_envs)
        reward, action = np.zeros(args.n_envs), -np.ones(args.n_envs, dtype=int)
        chunks = deque(maxlen=args.bptt // args.rollout_len)     # this episode's window

        for _ in range(args.episode_len // args.rollout_len):
            agent.train()
            if windowed:
                chunk, state, place, reward, action = act_chunk(agent, env, maze, state, place, reward,
                                                                action, goal_input_size, args, device)
                chunks.append(chunk)
                with torch.no_grad():
                    x = make_input(maze, place, reward, action, env.goal_idx, goal_input_size).to(device)
                    next_value = agent.step(x, state)[0]['value'].squeeze(1)
                loss = windowed_loss(agent, list(chunks), next_value, args)
                optimiser.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(agent.parameters(), args.grad_clip)
                optimiser.step()
                steps += args.rollout_len * args.n_envs
                continue

            rollout = {k: [] for k in ['logp', 'entropy', 'value', 'reward', 'at_node', 'h']}
            for t in range(args.rollout_len):
                x = make_input(maze, place, reward, action, env.goal_idx, goal_input_size).to(device)
                out, h, state = agent.step(x, state)
                policy = Categorical(logits=out['policy'])
                chosen = policy.sample()

                rollout['at_node'].append(torch.as_tensor(env.at_node(), device=device))
                place, reward, action = env.step(chosen.cpu().numpy())

                rollout['logp'].append(policy.log_prob(chosen))
                rollout['entropy'].append(policy.entropy())
                rollout['value'].append(out['value'].squeeze(1))
                rollout['reward'].append(torch.as_tensor(reward - args.step_cost, dtype=torch.float32, device=device))
                rollout['h'].append(h)

            with torch.no_grad():
                x = make_input(maze, place, reward, action, env.goal_idx, goal_input_size).to(device)
                next_value = agent.step(x, state)[0]['value'].squeeze(1)

            r = {k: torch.stack(v) for k, v in rollout.items()}
            loss = a2c_loss(r['logp'], r['entropy'], r['value'], r['reward'], next_value,
                            r['at_node'], args)
            if args.activity_l2:
                loss = loss + args.activity_l2 * (r['h'] ** 2).mean()

            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.parameters(), args.grad_clip)
            optimiser.step()

            state = state.detach()
            steps += args.rollout_len * args.n_envs

        if steps >= next_eval:
            evaluate_here()
            next_eval = next_point(schedule, steps)

    return agent, history, ceiling


def eval_schedule(total_steps, eval_every, early):
    """Steps at which to evaluate and checkpoint: 0, the early points, then every eval_every"""
    regular = [eval_every * k for k in range(1, int(total_steps // eval_every) + 1)]
    return sorted({0.0, *[e for e in early if e <= total_steps], *regular})


def next_point(schedule, steps):
    """The first scheduled point after `steps` (inf when none is left)"""
    return next((s for s in schedule if s > steps), np.inf)


def save_checkpoint(agent, args, path, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'state_dict': agent.state_dict(), 'args': vars(args), **(extra or {})}, path)


# ── resuming ──────────────────────────────────────────────────────────────────
def rng_states(rng, env, eval_env):
    """The four random streams a run draws from: tasks, env starts, evaluation, torch"""
    return {'tasks': rng.bit_generator.state, 'env': env.rng.bit_generator.state,
            'eval': eval_env.rng.bit_generator.state, 'torch': torch.get_rng_state()}


def restore_rngs(states, rng, env, eval_env):
    rng.bit_generator.state = states['tasks']
    env.rng.bit_generator.state = states['env']
    eval_env.rng.bit_generator.state = states['eval']
    torch.set_rng_state(states['torch'])


def latest_checkpoint(out_dir):
    """The newest checkpoint that can be resumed from (pilot checkpoints lack optimiser state)"""
    for path in sorted((Path(out_dir) / 'checkpoints').glob('step_*.pt'), reverse=True):
        saved = torch.load(path, weights_only=False)
        if 'optimiser' in saved:
            return saved
    return None


def load_history_rows(out_dir, up_to_steps):
    """history.jsonl rows up to and including a checkpoint's evaluation. The resumed run redoes
    anything later, so rows past the checkpoint (only possible if a run died mid-save) are ignored
    here; history.json, written at the end, is the clean record."""
    with open(Path(out_dir) / 'history.jsonl') as f:
        rows = [json.loads(line) for line in f]
    return [r for r in rows if r['steps'] <= up_to_steps]


def init_weights(agent, run_dir):
    """Start from a finished run's weights (a curriculum, e.g. ABC alone and then ABC/AB: --init_from).
    The cell, its size, the input and the heads must match; the optimiser and the step count start
    fresh, so the step-0 test records what the source net does on the new condition."""
    source = torch.load(utils.run_dir(run_dir) / 'model.pt', weights_only=False)['state_dict']
    shapes = {k: tuple(v.shape) for k, v in agent.state_dict().items()}
    theirs = {k: tuple(v.shape) for k, v in source.items()}
    if shapes != theirs:
        bad = sorted(k for k in shapes | theirs if shapes.get(k) != theirs.get(k))
        raise ValueError(f'{run_dir} does not fit this net; mismatched: {bad}')
    agent.load_state_dict(source)


def init_suffix(args):
    """'_init<condition>' of the run whose weights start this one, from its folder name
    (trained_models/rl_S3_gru_Lnew_s2_bptt64 -> '_initS3'); '' without --init_from"""
    if not getattr(args, 'init_from', None):
        return ''
    parts = Path(args.init_from).name.split('_')
    return f"_init{parts[1] if len(parts) > 1 else parts[0]}"


def run_id(args):
    rid = f'rl_{args.condition}_{args.cell}_L{args.level}_s{args.seed}'
    rid += f'_h{args.n_hidden}' if args.n_hidden != 128 else ''
    rid += f'_bptt{args.bptt}' if args.bptt != args.rollout_len else ''
    rid += f'_l2-{args.activity_l2:g}' if args.activity_l2 else ''
    return rid + init_suffix(args)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Train an RNN agent with A2C on a loop task')
    parser.add_argument('--condition', default='C1', help='C1-C4 or S5/S3/S2, see tasks.py')
    parser.add_argument('--cell', default='lstm', help='vanilla, leaky, gru or lstm')
    parser.add_argument('--level', default='new', help="training loops: '5', '35', '100', '250' or 'new'")
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--total_steps', type=float, default=2e7, help='env steps summed over envs')
    # 32 x 32 gives one update per 1024 steps; 128 x 64 (8192) did not learn one goal in 1e6 steps
    parser.add_argument('--n_envs', type=int, default=32)
    parser.add_argument('--episode_len', type=int, default=320)
    parser.add_argument('--rollout_len', type=int, default=32)
    parser.add_argument('--bptt', type=int, default=None,
                        help='backprop window in steps, a multiple of rollout_len (default: rollout_len)')
    parser.add_argument('--n_hidden', type=int, default=128)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--entropy', type=float, default=0.01)
    parser.add_argument('--value_coef', type=float, default=0.5)
    parser.add_argument('--grad_clip', type=float, default=0.5)
    parser.add_argument('--step_cost', type=float, default=0.01)
    parser.add_argument('--activity_l2', type=float, default=0.0, help='energy penalty on h')
    parser.add_argument('--eval_every', type=float, default=5e6)
    parser.add_argument('--early_evals', type=lambda x: [float(v) for v in x.split(',') if v],
                        default=[1e5, 2e5, 5e5, 1e6, 2e6],
                        help="extra early checkpoints, comma list; '' for none")
    parser.add_argument('--n_eval', type=int, default=256)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', default='cpu', help="'cpu' or 'cuda'")
    parser.add_argument('--out_dir', default=None, help='default: trained_models/<run id>')
    parser.add_argument('--resume', action='store_true',
                        help='continue from the latest checkpoint in out_dir; a finished run exits')
    parser.add_argument('--init_from', default=None,
                        help="a finished run's folder whose weights start this run (a curriculum); "
                             "same cell, size, input and heads; the run id gets _init<its condition>")
    args = parser.parse_args(argv)
    args.bptt = args.bptt or args.rollout_len
    return args


# %%
if __name__ == '__main__':

    args = parse_args()
    out_dir = return_paths()['trained_models'] / run_id(args) if args.out_dir is None else Path(args.out_dir)
    if out_dir.exists() and not args.resume:
        raise FileExistsError(f'{out_dir} exists; runs are never overwritten (use --resume)')
    if (out_dir / 'model.pt').exists():
        print(f'{out_dir} is finished; nothing to do')
        raise SystemExit(0)

    out_dir.mkdir(parents=True, exist_ok=True)
    agent, history, ceiling = train(args, out_dir)

    save_checkpoint(agent, args, out_dir / 'model.pt')
    with open(out_dir / 'history.json', 'w') as f:
        json.dump({'args': vars(args), 'oracle_reward_per_100': ceiling, 'history': history}, f, indent=1)
    print(f'Saved {out_dir}')

    from taskspace_rnns.plotting import plot_training_curves
    plot_training_curves([out_dir], ceiling, out_dir / 'training_curve.pdf')
    print(f"Saved {out_dir / 'training_curve.pdf'}")
