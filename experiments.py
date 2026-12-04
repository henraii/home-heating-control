import numpy as np
import matplotlib.pyplot as plt
import mdp
import hmm
import qlearning
import sim

weeks = 20


def evaluate(controller, Q, threshold=0.5):
    results = []
    for seed in range(weeks):
        home, observations, beliefs = sim.week(seed)
        beliefs = np.where(beliefs > threshold, 1.0, 0.0)
        temps, acts, rewards = sim.run(controller, home, beliefs, Q, seed + 100)
        results.append(sim.summary(home, temps, acts, rewards))
    return np.array(results, dtype=float)


def policy_controller(policy):
    def controller(temp, belief, present, hour, Q):
        return policy[(temp, int(belief > 0.5), sim.period(hour))]
    return controller


Q = sim.load_q()
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

print("1. Удирдлагын харьцуулалт (20 долоо хоног, дундаж ± стандарт хазайлт)")
print(f"{'':<36} {'Эрчим хүч':>14} {'Тав тух':>14} {'Шагнал':>14}")
names, energy_mean, energy_std, comfort_mean = [], [], [], []
for name, controller in sim.controllers.items():
    r = evaluate(controller, Q)
    m, s = r.mean(axis=0), r.std(axis=0)
    print(f"{name:<36} {m[0]:>7.1f} ± {s[0]:<4.1f} {m[1]:>7.1%} ± {s[1]:<4.1%} {m[3]:>7.0f} ± {s[3]:<4.0f}")
    names.append(name.replace(" (", "\n("))
    energy_mean.append(m[0])
    energy_std.append(s[0])
    comfort_mean.append(m[1])
ax = axes[0, 0]
bars = ax.bar(range(len(names)), energy_mean, yerr=energy_std, color=["#f4a261", "#6c757d", "#d62828", "#1d70b8"], capsize=4)
for b, c in zip(bars, comfort_mean):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"тав тух\n{c:.1%}", ha="center", fontsize=8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=7)
ax.set_ylim(0, max(energy_mean) * 1.25)
ax.set_ylabel("кВт·ц / долоо хоног")
ax.set_title("1. Удирдлагын харьцуулалт")

print()
print("2. HMM-ийн нарийвчлал (хуваарьт өгөгдөл)")
motion_acc, forward_acc, viterbi_acc = [], [], []
for seed in range(weeks):
    home, observations, beliefs = sim.week(seed)
    motion_acc.append(np.mean(np.array([o[0] for o in observations]) == home))
    forward_acc.append(np.mean((beliefs > 0.5) == (home == 1)))
    viterbi_acc.append(np.mean((np.array(hmm.viterbi(observations)) == 0) == (home == 1)))
print(f"Зөвхөн хөдөлгөөн мэдрэгч: {np.mean(motion_acc):.3f}")
print(f"HMM forward:              {np.mean(forward_acc):.3f}")
print(f"HMM Viterbi:              {np.mean(viterbi_acc):.3f}")

print()
print("3. HMM-ийн босго")
print(f"{'Босго':>6} {'Эрчим хүч':>10} {'Тав тух':>9} {'Шагнал':>8}")
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
th_energy, th_comfort = [], []
for th in thresholds:
    m = evaluate(sim.q_hmm, Q, th).mean(axis=0)
    th_energy.append(m[0])
    th_comfort.append(m[1])
    print(f"{th:>6.1f} {m[0]:>10.1f} {m[1]:>9.1%} {m[3]:>8.0f}")
ax = axes[0, 1]
ax.plot(thresholds, th_comfort, "o-", color="#2a9d8f")
ax.set_xlabel("P(хүн байгаа) босго")
ax.set_ylabel("Тав тухтай хугацаа", color="#2a9d8f")
ax2 = ax.twinx()
ax2.plot(thresholds, th_energy, "s--", color="#d62828")
ax2.set_ylabel("кВт·ц", color="#d62828")
ax.set_title("3. HMM-ийн босгын нөлөө")

print()
print("4. Эрчим хүчний жин (value iteration бодлого)")
print(f"{'Жин':>4} {'Эрчим хүч':>10} {'Тав тух':>9}")
weights = [0.5, 1, 2, 3, 4, 5, 6, 8]
w_energy, w_comfort = [], []
original = mdp.energy_weight
for w in weights:
    mdp.energy_weight = w
    V, policy = mdp.value_iteration()
    m = evaluate(policy_controller(policy), Q).mean(axis=0)
    w_energy.append(m[0])
    w_comfort.append(m[1])
    print(f"{w:>4} {m[0]:>10.1f} {m[1]:>9.1%}")
mdp.energy_weight = original
ax = axes[1, 0]
ax.plot(w_energy, w_comfort, "o-", color="#6a4c93")
for w, e, c in zip(weights, w_energy, w_comfort):
    ax.annotate(f"w={w}", (e, c), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("кВт·ц / долоо хоног")
ax.set_ylabel("Тав тухтай хугацаа")
ax.set_title("4. Эрчим хүч ба тав тухын тэнцвэр")

print()
print("5. Q-learning-ийн тохиргоо")
print(f"{'Эпизод':>7} {'α зэрэг':>8} {'VI-тай таарсан':>15} {'Шагнал':>8}")
V, best = mdp.value_iteration()
original_episodes, original_power = qlearning.episodes, qlearning.alpha_power
for power in [0.5, 0.8]:
    agree_list = []
    counts = [1000, 2000, 5000, 10000, 20000]
    for e in counts:
        qlearning.episodes, qlearning.alpha_power = e, power
        Qe, _ = qlearning.train()
        agree = sum(qlearning.choose(Qe, *s) == best[s] for s in mdp.states)
        agree_list.append(agree / len(mdp.states))
        m = evaluate(sim.q_hmm, Qe).mean(axis=0)
        print(f"{e:>7} {power:>8} {agree:>11}/{len(mdp.states)} {m[3]:>8.0f}")
    axes[1, 1].plot(counts, agree_list, "o-", label=f"α = 1/n^{power}")
qlearning.episodes, qlearning.alpha_power = original_episodes, original_power
ax = axes[1, 1]
ax.set_xscale("log")
ax.set_xlabel("Эпизодын тоо")
ax.set_ylabel("Value iteration-тай таарсан хувь")
ax.set_title("5. Q-learning сургалтын хэмжээ")
ax.legend()

for ax in axes.flat:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("experiments.png", dpi=150)
