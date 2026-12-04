import numpy as np
import matplotlib.pyplot as plt
import mdp

alpha_power = 0.8
epsilon_start = 1.0
epsilon_end = 0.05
episodes = 30000
steps = 48


def index(state):
    t, p, h, o = state
    return mdp.temps.index(t), p, h, o


def train(seed=0, Q=None, n=None):
    rng = np.random.default_rng(seed)
    n = n or episodes
    if Q is None:
        Q = np.zeros((len(mdp.temps), 2, len(mdp.periods), len(mdp.outs), len(mdp.actions)))
    else:
        Q = Q.copy()
    visits = np.zeros_like(Q)
    rewards = []
    for ep in range(n):
        epsilon = max(epsilon_end, epsilon_start - ep / (n * 0.7))
        state = (int(rng.choice(mdp.temps)), int(rng.integers(2)), int(rng.integers(len(mdp.periods))), int(rng.integers(len(mdp.outs))))
        total = 0
        for _ in range(steps):
            s = index(state)
            if rng.random() < epsilon:
                action = int(rng.integers(len(mdp.actions)))
            else:
                action = int(np.argmax(Q[s]))
            next_state, r = mdp.step(state, action, rng)
            s2 = index(next_state)
            visits[s][action] += 1
            alpha = 1 / visits[s][action] ** alpha_power
            learn(Q, s, action, r, s2, alpha)
            state = next_state
            total += r
        rewards.append(total / steps)
    return Q, rewards


def learn(Q, s, action, r, s2, alpha):
    Q[s][action] += alpha * (r + mdp.gamma * Q[s2].max() - Q[s][action])


def choose(Q, temp, present, period, out):
    return int(np.argmax(Q[mdp.temps.index(temp), present, period, out]))


if __name__ == "__main__":
    Q, rewards = train()
    np.save("q_table.npy", Q)

    print("Эпизодын дундаж шагнал:")
    for k in range(0, episodes, 3000):
        print(f"{k + 1:>6}-{k + 3000:<6} {np.mean(rewards[k:k + 3000]):>7.2f}")

    learned = {s: choose(Q, *s) for s in mdp.states}
    V, policy = mdp.value_iteration()
    same = sum(learned[s] == policy[s] for s in mdp.states)
    print()
    mdp.show(learned)
    print(f"\nValue iteration-тай таарсан: {same}/{len(mdp.states)}")

    window = 200
    smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, alpha=0.2, color="tab:blue", label="эпизод")
    plt.plot(range(window - 1, episodes), smooth, color="tab:blue", label=f"{window} эпизодын дундаж")
    plt.xlabel("Эпизод")
    plt.ylabel("Алхмын дундаж шагнал")
    plt.title("Q-learning сургалтын явц")
    plt.legend()
    plt.tight_layout()
    plt.savefig("learning_curve.png", dpi=150)
