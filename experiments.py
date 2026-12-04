import numpy as np
import matplotlib.pyplot as plt
import mdp
import hmm
import qlearning
import sim

weeks = 20
test_seeds = range(weeks)
train_seeds = range(100, 104)


def evaluate(controller, Q, truth=False, miss=0.0, m=hmm.model):
    results = []
    for seed in test_seeds:
        home, observations, beliefs, t_out = sim.week(seed, miss=miss, m=m)
        if truth:
            beliefs = home.astype(float)
        temps, acts, rewards = sim.run(controller, home, beliefs, t_out, Q, seed + 100)
        results.append(sim.summary(home, temps, acts, rewards))
    return np.array(results, dtype=float)


def accuracy(m=hmm.model, miss=0.0, method="forward"):
    result = []
    for seed in test_seeds:
        home, observations, _, _ = sim.week(seed, miss=miss)
        if method == "motion":
            guess = np.array([o[0] for o in observations])
        elif method == "viterbi":
            guess = 1 - np.array(hmm.viterbi(observations, m))
        else:
            guess = (hmm.forward(observations, m)[:, 0] > 0.5).astype(int)
        result.append(np.mean(guess == home))
    return np.mean(result)


def training_data(miss=0.0):
    observations = []
    for seed in train_seeds:
        observations += sim.week(seed, miss=miss)[1]
    return observations


def policy_controller(policy):
    def controller(temp, belief, hour, out, Q):
        return policy[(temp, int(belief > sim.threshold), sim.period(hour), out)]
    return controller


Q = sim.load_q()
fig, axes = plt.subplots(2, 4, figsize=(22, 10))

print(f"1. Удирдлагын харьцуулалт ({weeks} долоо хоног, дундаж ± стандарт хазайлт)")
print(f"{'':<36} {'Эрчим хүч':>14} {'Тав тух':>15} {'Шагнал':>13}")
rows = list(sim.controllers.items()) + [("Q-learning + үнэн мэдээлэл", sim.q_hmm)]
names, energy_mean, energy_std, comfort_mean = [], [], [], []
for i, (name, controller) in enumerate(rows):
    r = evaluate(controller, Q, truth=i == len(rows) - 1)
    m, s = r.mean(axis=0), r.std(axis=0)
    print(f"{name:<36} {m[0]:>7.1f} ± {s[0]:<4.1f} {m[1]:>7.1%} ± {s[1]:<5.1%} {m[3]:>6.0f} ± {s[3]:<4.0f}")
    names.append(["Тогтмол\nхалаалт", "Термостат\n21°C", "Q-learning\n+ HMM", "Q-learning\n+ үнэн"][i])
    energy_mean.append(m[0])
    energy_std.append(s[0])
    comfort_mean.append(m[1])
ax = axes[0, 0]
bars = ax.bar(range(len(names)), energy_mean, yerr=energy_std, color=["#f4a261", "#6c757d", "#d62828", "#1d70b8"], capsize=4)
for b, c in zip(bars, comfort_mean):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 8, f"тав тух\n{c:.1%}", ha="center", fontsize=8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels(names, fontsize=8)
ax.set_ylim(0, max(energy_mean) * 1.25)
ax.set_ylabel("кВт·ц / долоо хоног")
ax.set_title("1. Удирдлагын харьцуулалт")

print()
print("2. HMM-ийн нарийвчлал")
learned_time, _ = hmm.baum_welch(training_data(), hmm.model, 50, learn_emit=(2,))
learned_all, _ = hmm.baum_welch(training_data(), hmm.guess, 50)
methods = [
    ("Зөвхөн хөдөлгөөн", accuracy(method="motion")),
    ("Эхний таамаг", accuracy(hmm.guess)),
    ("Baum-Welch (бүгдийг)", accuracy(learned_all)),
    ("Гараар (forward)", accuracy()),
    ("Гараар (Viterbi)", accuracy(method="viterbi")),
    ("Baum-Welch (зөвхөн цаг)", accuracy(learned_time)),
]
for name, value in methods:
    print(f"{name:<26} {value:.3f}")
ax = axes[0, 1]
ax.barh(range(len(methods)), [v for _, v in methods], color=["#adb5bd", "#adb5bd", "#e9c46a", "#1d70b8", "#1d70b8", "#2a9d8f"])
for i, (_, v) in enumerate(methods):
    ax.text(v + 0.005, i, f"{v:.1%}", va="center", fontsize=9)
ax.set_yticks(range(len(methods)))
ax.set_yticklabels([n for n, _ in methods], fontsize=8)
ax.set_xlim(0.5, 1.0)
ax.invert_yaxis()
ax.set_title("2. HMM-ийн нарийвчлал")

print()
print("3. HMM-ийн босго")
print(f"{'Босго':>6} {'Эрчим хүч':>10} {'Тав тух':>9} {'Шагнал':>8}")
thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
th_energy, th_comfort = [], []
original = sim.threshold
for th in thresholds:
    sim.threshold = th
    m = evaluate(sim.q_hmm, Q).mean(axis=0)
    th_energy.append(m[0])
    th_comfort.append(m[1])
    print(f"{th:>6.1f} {m[0]:>10.1f} {m[1]:>9.1%} {m[3]:>8.0f}")
sim.threshold = original
ax = axes[0, 2]
ax.plot(thresholds, th_comfort, "o-", color="#2a9d8f")
ax.set_xlabel("P(хүн байгаа) босго")
ax.set_ylabel("Тав тухтай хугацаа", color="#2a9d8f")
ax2 = ax.twinx()
ax2.plot(thresholds, th_energy, "s--", color="#d62828")
ax2.set_ylabel("кВт·ц", color="#d62828")
ax2.set_ylim(130, 150)
ax.set_title("3. HMM-ийн босгын нөлөө")

print()
print("4. Эрчим хүчний жин (value iteration бодлого)")
print(f"{'Жин':>4} {'Эрчим хүч':>10} {'Тав тух':>9}")
weights = [0.5, 1, 2, 3, 4, 6, 8]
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
ax = axes[0, 3]
ax.plot(w_energy, w_comfort, "o-", color="#6a4c93")
for w, e, c in zip(weights, w_energy, w_comfort):
    ax.annotate(f"w={w}", (e, c), textcoords="offset points", xytext=(5, 5), fontsize=8)
ax.set_xlabel("кВт·ц / долоо хоног")
ax.set_ylabel("Тав тухтай хугацаа")
ax.set_title("4. Эрчим хүч ба тав тухын тэнцвэр")

print()
print("5. Мэдрэгчийн алдаа (хөдөлгөөн мэдрэгч хүнийг алгасах магадлал)")
print(f"{'Алдаа':>6} {'Хөдөлгөөн':>10} {'HMM':>7} {'HMM+BW':>8} {'Тав тух':>9} {'Тав тух+BW':>11}")
misses = [0.0, 0.2, 0.4, 0.6, 0.8]
fail = {"motion": [], "hmm": [], "bw": [], "comfort": [], "comfort_bw": []}
for miss in misses:
    relearned, _ = hmm.baum_welch(training_data(miss), hmm.model, 50, learn_emit=(0,))
    fail["motion"].append(accuracy(method="motion", miss=miss))
    fail["hmm"].append(accuracy(miss=miss))
    fail["bw"].append(accuracy(relearned, miss=miss))
    fail["comfort"].append(evaluate(sim.q_hmm, Q, miss=miss).mean(axis=0)[1])
    fail["comfort_bw"].append(evaluate(sim.q_hmm, Q, miss=miss, m=relearned).mean(axis=0)[1])
    print(f"{miss:>6.0%} {fail['motion'][-1]:>10.3f} {fail['hmm'][-1]:>7.3f} {fail['bw'][-1]:>8.3f} {fail['comfort'][-1]:>9.1%} {fail['comfort_bw'][-1]:>11.1%}")
ax = axes[1, 0]
ax.plot(misses, fail["motion"], "o-", color="#adb5bd", label="зөвхөн хөдөлгөөн")
ax.plot(misses, fail["hmm"], "o-", color="#1d70b8", label="HMM (гараар)")
ax.plot(misses, fail["bw"], "o-", color="#2a9d8f", label="HMM + Baum-Welch")
ax.plot(misses, fail["comfort"], "s--", color="#d62828", label="тав тух (HMM)")
ax.plot(misses, fail["comfort_bw"], "s--", color="#f4a261", label="тав тух (HMM + BW)")
ax.set_xlabel("Хөдөлгөөн мэдрэгчийн алдаа")
ax.set_ylabel("Нарийвчлал / тав тух")
ax.set_title("5. Мэдрэгчийн алдааны нөлөө")
ax.legend(fontsize=8)

print()
print("6. Q-learning-ийн тохиргоо")
print(f"{'Эпизод':>7} {'α зэрэг':>8} {'VI-тай таарсан':>15} {'Шагнал':>8}")
V, best = mdp.value_iteration()
original_power = qlearning.alpha_power
counts = [1000, 3000, 10000, 30000]
for power in [0.5, 0.8]:
    qlearning.alpha_power = power
    agree_list = []
    for e in counts:
        Qe, _ = qlearning.train(n=e)
        agree = sum(qlearning.choose(Qe, *s) == best[s] for s in mdp.states)
        agree_list.append(agree / len(mdp.states))
        m = evaluate(sim.q_hmm, Qe).mean(axis=0)
        print(f"{e:>7} {power:>8} {agree:>11}/{len(mdp.states)} {m[3]:>8.0f}")
    axes[1, 1].plot(counts, agree_list, "o-", label=f"α = 1/n^{power}")
qlearning.alpha_power = original_power
ax = axes[1, 1]
ax.set_xscale("log")
ax.set_xlabel("Эпизодын тоо")
ax.set_ylabel("Value iteration-тай таарсан хувь")
ax.set_title("6. Q-learning сургалтын хэмжээ")
ax.legend()

print()
print("7. Хуваарь өөрчлөгдөх (4 долоо хоног өдрийн ажил -> 8 долоо хоног шөнийн ээлж)")
seeds = [0, 1, 2]
fixed = np.mean([sim.adapt(Q, s, learn=False) for s in seeds], axis=0)
adaptive = np.mean([sim.adapt(Q, s, learn=True) for s in seeds], axis=0)
print(f"{'Долоо хоног':>11} {'Хуваарь':>8} | {'Тав тух':>8} {'HMM':>6} {'Шагнал':>7} | {'Тав тух':>8} {'HMM':>6} {'Шагнал':>7}")
print(f"{'':>20} | {'тогтмол систем':^23} | {'дасан зохицох систем':^23}")
for w in range(len(fixed)):
    kind = "өдөр" if w < 4 else "шөнө"
    f, a = fixed[w], adaptive[w]
    print(f"{w + 1:>11} {kind:>8} | {f[1]:>8.1%} {f[4]:>6.2f} {f[3]:>7.0f} | {a[1]:>8.1%} {a[4]:>6.2f} {a[3]:>7.0f}")
late = slice(6, None)
print(f"Шөнийн ээлж 7-12 дахь долоо хоног: тогтмол тав тух {fixed[late, 1].mean():.1%}, HMM {fixed[late, 4].mean():.2f}, шагнал {fixed[late, 3].mean():.0f}"
      f" | дасан зохицох тав тух {adaptive[late, 1].mean():.1%}, HMM {adaptive[late, 4].mean():.2f}, шагнал {adaptive[late, 3].mean():.0f}")
x = np.arange(1, len(fixed) + 1)
ax = axes[1, 2]
ax.plot(x, fixed[:, 4], "o-", color="#adb5bd", label="HMM нарийвчлал (тогтмол)")
ax.plot(x, adaptive[:, 4], "o-", color="#2a9d8f", label="HMM нарийвчлал (дасан зохицох)")
ax.plot(x, fixed[:, 1], "s--", color="#6c757d", label="тав тух (тогтмол)")
ax.plot(x, adaptive[:, 1], "s--", color="#d62828", label="тав тух (дасан зохицох)")
ax.axvline(4.5, color="#333333", ls=":")
ax.text(4.6, 1.035, "шөнийн ээлж →", fontsize=9)
ax.set_ylim(0.3, 1.07)
ax.set_xlabel("Долоо хоног")
ax.set_title("7. Шинэ хуваарьт дасан зохицох")
ax.legend(fontsize=8, loc="lower right", ncol=2)

print()
print("8. Baum-Welch-ийн нийлэлт (HMM-ээс үүсгэсэн 1000 цаг)")
hidden, observations = hmm.sample(1000, np.random.default_rng(0))
learned, history = hmm.baum_welch(observations)
print(f"log-likelihood {history[0]:.1f} -> {history[-1]:.1f}")
print(f"нарийвчлал: эхний таамаг {hmm.accuracy(hidden, observations, hmm.guess):.3f}, сурсан {hmm.accuracy(hidden, observations, learned):.3f}, жинхэнэ загвар {hmm.accuracy(hidden, observations):.3f}")
ax = axes[1, 3]
ax.plot(range(1, len(history) + 1), history, color="#2a9d8f")
ax.set_xlabel("Давталт")
ax.set_ylabel("log-likelihood")
ax.set_title("8. Baum-Welch сургалт")

for ax in axes.flat:
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("experiments.png", dpi=130)
