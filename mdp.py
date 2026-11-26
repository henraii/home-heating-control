import numpy as np

temps = list(range(14, 27))
presence = [0, 1]
periods = ["шөнө", "өглөө", "өдөр", "орой"]
actions = ["бууруулах", "хэвийн", "нэмэгдүүлэх"]
states = [(t, p, h) for t in temps for p in presence for h in range(len(periods))]

hours = [8, 4, 6, 6]
leave = [0.02, 0.25, 0.05, 0.05]
arrive = [0.05, 0.02, 0.03, 0.35]
energy = [0, 1, 2]
energy_weight = 3
comfort_low = 20
comfort_high = 23
safe_low = 16
gamma = 0.9


def clamp(t):
    return min(max(t, temps[0]), temps[-1])


def effect(t, action):
    loss = 0.04 * (t - 12)
    if action == 0:
        down = min(0.95, 0.5 + loss)
        return {-1: down, 0: 1 - down}
    if action == 1:
        return {-1: loss, 0: 1 - loss}
    up2 = 0.7 - loss
    return {1: 1 - up2, 2: up2}


def presence_change(p, h):
    if p == 1:
        return {0: leave[h], 1: 1 - leave[h]}
    return {1: arrive[h], 0: 1 - arrive[h]}


def period_change(h):
    nxt = (h + 1) % len(periods)
    return {nxt: 1 / hours[h], h: 1 - 1 / hours[h]}


def reward(state, action):
    t, p, h = state
    if p == 1:
        if comfort_low <= t <= comfort_high:
            comfort = 10
        else:
            comfort = -2 * min(abs(t - comfort_low), abs(t - comfort_high))
    else:
        comfort = -5 if t < safe_low else 0
    return comfort - energy_weight * energy[action]


def transitions(state, action):
    t, p, h = state
    result = []
    for dt, pt in effect(t, action).items():
        for p2, pp in presence_change(p, h).items():
            for h2, ph in period_change(h).items():
                result.append((pt * pp * ph, (clamp(t + dt), p2, h2)))
    return result


def step(state, action, rng):
    outcomes = transitions(state, action)
    probs = [o[0] for o in outcomes]
    i = rng.choice(len(outcomes), p=probs)
    return outcomes[i][1], reward(state, action)


def q_value(V, state, action):
    return reward(state, action) + gamma * sum(pr * V[s2] for pr, s2 in transitions(state, action))


def value_iteration(theta=1e-4):
    V = {s: 0.0 for s in states}
    while True:
        delta = 0
        for s in states:
            best = max(q_value(V, s, a) for a in range(len(actions)))
            delta = max(delta, abs(best - V[s]))
            V[s] = best
        if delta < theta:
            break
    policy = {s: int(np.argmax([q_value(V, s, a) for a in range(len(actions))])) for s in states}
    return V, policy


def show(policy):
    mark = ["↓", "=", "↑"]
    head = " ".join(f"{name:^9}" for name in periods)
    print(f"{'':>4}   {head}")
    print(f"{'T':>4}   " + " ".join(f"{'үгүй тийм':^9}" for _ in periods))
    for t in temps:
        row = " ".join(f"{mark[policy[(t, 0, h)]]:^4} {mark[policy[(t, 1, h)]]:^4}" for h in range(len(periods)))
        print(f"{t:>4}   {row}")
    print("\n↓ бууруулах   = хэвийн   ↑ нэмэгдүүлэх   (үгүй/тийм = гэрт хүн байгаа эсэх)")


if __name__ == "__main__":
    V, policy = value_iteration()
    show(policy)
