"""Audit the saved policies used in Appendix F.

Run from the project directory:
    python appendix-figures/audit_pricing_policies.py /path/to/mem
Requires NumPy. Uses the exported (rounded) Q-tables and no training.
"""

from argparse import ArgumentParser
from collections import deque
from pathlib import Path

import numpy as np


PRICES = np.arange(5) / 6
DISCOUNT = 0.95
CASES = (
    (1, 1, 2),
    (1, 4, 3),
    (2, 3, 3),
    (3, 1, 3),
    (4, 1, 3),
    (5, 1, 3),
)


def stage_profit(price, rival_price):
    market_share = np.where(price < rival_price, 1, np.where(price == rival_price, 0.5, 0))
    return price * (1 - price) * market_share


def greedy_probabilities(q_rows, tie_rule):
    maxima = q_rows == q_rows.max(axis=-1, keepdims=True)
    if tie_rule == 'uniform':
        return maxima / maxima.sum(axis=-1, keepdims=True)
    if tie_rule == 'first':
        return np.arange(5) == maxima.argmax(axis=-1, keepdims=True)
    return np.arange(5) == 4 - maxima[..., ::-1].argmax(axis=-1, keepdims=True)


def audit(own_q, rival_q, own_memory, rival_memory, focal_action, tie_rule='uniform'):
    # Store only the full history needed by either frozen policy.
    length = max(1, own_memory, rival_memory)
    states = np.arange(5**length)
    actions = np.arange(5)
    focal_state = focal_action * (5**length - 1) // 4
    after_own_move = actions[None, :] * 5**(length - 1) + states[:, None] // 5
    after_rival_move = actions[None, None, :] * 5**(length - 1) + after_own_move[:, :, None] // 5

    own_policy = greedy_probabilities(own_q[states // 5**(length - own_memory)], tie_rule)
    rival_policy = greedy_probabilities(rival_q[after_own_move // 5**(length - rival_memory)], tie_rule)
    last_rival_price = PRICES[states // 5**(length - 1)]
    first_profit = stage_profit(PRICES[None, :], last_rival_price[:, None])
    second_profit = stage_profit(PRICES[:, None], PRICES[None, :])
    reward = first_profit + DISCOUNT * (rival_policy * second_profit).sum(axis=2)

    # Evaluate the frozen learner policy, then solve the unrestricted response problem.
    value_policy = np.zeros(len(states))
    value_best = np.zeros(len(states))
    discount_two_moves = DISCOUNT**2
    for _ in range(500):
        action_policy = reward + discount_two_moves * (rival_policy * value_policy[after_rival_move]).sum(axis=2)
        action_best = reward + discount_two_moves * (rival_policy * value_best[after_rival_move]).sum(axis=2)
        update_policy = (own_policy * action_policy).sum(axis=1)
        update_best = action_best.max(axis=1)
        change = max(
            np.max(np.abs(update_policy - value_policy)),
            np.max(np.abs(update_best - value_best)),
        )
        value_policy, value_best = update_policy, update_best
        if change < 1e-12:
            break
    else:
        raise RuntimeError('The value updates did not reach the stated tolerance.')

    value = value_policy[focal_state]
    gain_one_move = action_policy[focal_state] - value
    gain_best = value_best[focal_state] - value

    # Check whether the maximizing response follows a deterministic path from the focal state.
    state = focal_state
    visited = set()
    path = []
    min_rival_margin = np.inf
    while state not in visited:
        visited.add(state)
        price = action_best[state].argmax()
        rival_actions = np.flatnonzero(rival_policy[state, price])
        if len(rival_actions) != 1:
            break
        rival_action = rival_actions[0]
        path.append((int(price), int(rival_action)))
        rival_row = rival_q[after_own_move[state, price] // 5**(length - rival_memory)]
        top_two = np.sort(rival_row)[-2:]
        min_rival_margin = min(min_rival_margin, top_two[1] - top_two[0])
        state = after_rival_move[state, price, rival_action]

    return value, value_best[focal_state], gain_one_move, gain_best, path, min_rival_margin


def focal_history_basin(tables, memory_two, focal_action):
    """Count states that reach the focal history under the two greedy policies."""
    history_count = 5**memory_two
    histories = np.arange(history_count)
    focal_history = focal_action * (history_count - 1) // 4
    predecessors = [[] for _ in range(2 * history_count)]
    for firm, memory in enumerate((1, memory_two)):
        rows = tables[firm][histories // 5**(memory_two - memory)]
        maxima = rows == rows.max(axis=1, keepdims=True)
        if not (maxima.sum(axis=1) == 1).all():
            raise ValueError('The deterministic basin audit requires unique greedy prices.')
        successor_history = maxima.argmax(axis=1) * (history_count // 5) + histories // 5
        successors = (1 - firm) * history_count + successor_history
        for history, successor in enumerate(successors):
            predecessors[successor].append(firm * history_count + history)

    focal_states = (focal_history, history_count + focal_history)
    if not all(
        state in predecessors[other] for state, other in (focal_states, focal_states[::-1])
    ):
        raise ValueError('The constant focal history must be closed under both policies.')
    distance = np.full(2 * history_count, -1)
    distance[list(focal_states)] = 0
    queue = deque(focal_states)
    while queue:
        target = queue.popleft()
        for origin in predecessors[target]:
            if distance[origin] < 0:
                distance[origin] = distance[target] + 1
                queue.append(origin)
    return history_count, int(np.count_nonzero(distance >= 0)), int(distance.max())


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('data_directory', type=Path)
    args = parser.parse_args()
    root = args.data_directory / 'runs_T100M_rust' / 'q_tables'
    for m2, seed, focal_action in CASES:
        case = root / f'm1-1_m2-{m2}_seed-{seed}'
        tables = [
            np.loadtxt(case / f'Q{i}_seed_{seed}.csv', delimiter=',', skiprows=1)
            for i in (1, 2)
        ]
        histories, reached, max_steps = focal_history_basin(tables, m2, focal_action)
        print(f'(1,{m2}) seed={seed} histories={histories} reached={reached}/{2*histories} '
              f'max_steps={max_steps}')
        if focal_action == 3:
            focal_row_two = focal_action * (histories - 1) // 4
            gaps = [tables[0][3, 3] - tables[0][3, 2],
                    tables[1][focal_row_two, 3] - tables[1][focal_row_two, 2]]
            print(f'(1,{m2}) seed={seed} learned Q losses={np.round(gaps, 6)}')
        for i, j, m_i, m_j in ((0, 1, 1, m2), (1, 0, m2, 1)):
            value, best, single, gap, path, margin = audit(
                tables[i], tables[j], m_i, m_j, focal_action
            )
            # For positive gaps, verify that first/last tie-breaking also gives the same value.
            if gap > 1e-7:
                for rule in ('first', 'last'):
                    _, check, _, _, _, _ = audit(tables[i], tables[j], m_i, m_j, focal_action, rule)
                    assert np.isclose(check, best, atol=1e-10, rtol=0)
            print(
                f'(1,{m2}) seed={seed} firm={i+1} focal={focal_action}/6 '
                f'policy={value:.6f} best={best:.6f} gap={gap:.6f} '
                f'single gains={np.round(single, 6)} path={path} min_rival_margin={margin:.6f}'
            )


if __name__ == '__main__':
    main()
