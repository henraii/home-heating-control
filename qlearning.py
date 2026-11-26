import numpy as np
import matplotlib.pyplot as plt
import mdp

alpha_power = 0.8
epsilon_start = 1.0
epsilon_end = 0.05
episodes = 20000
steps = 48


def index(state):
    t, p, h = state
    return mdp.temps.index(t), p, h


def train(seed=0):
    rng = np.random.default_rng(seed)
    Q = np.zeros((len(mdp.temps), 2, len(mdp.periods), len(mdp.actions)))
    visits = np.zeros_like(Q)
    rewards = []
    for ep in range(episodes):
        epsilon = max(epsilon_end, epsilon_start - ep / (episodes * 0.7))
        state = (int(rng.choice(mdp.temps)), int(rng.integers(2)), int(rng.integers(len(mdp.periods))))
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
            Q[s][action] += alpha * (r + mdp.gamma * Q[s2].max() - Q[s][action])
            state = next_state
            total += r
        rewards.append(total / steps)
    return Q, rewards


def choose(Q, temp, present, period):
    return int(np.argmax(Q[mdp.temps.index(temp), present, period]))


if __name__ == "__main__":
    Q, rewards = train()
    np.save("q_table.npy", Q)

    print("Эпизодын дундаж шагнал:")
    for k in range(0, episodes, 2000):
        print(f"{k + 1:>6}-{k + 2000:<6} {np.mean(rewards[k:k + 2000]):>7.2f}")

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
