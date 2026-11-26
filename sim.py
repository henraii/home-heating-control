from pathlib import Path
import numpy as np
import mdp
import hmm
import qlearning

days = ["Даваа", "Мягмар", "Лхагва", "Пүрэв", "Баасан", "Бямба", "Ням"]
q_file = Path(__file__).parent / "q_table.npy"


def load_q():
    if q_file.exists():
        return np.load(q_file)
    Q, _ = qlearning.train()
    np.save(q_file, Q)
    return Q


def period(hour):
    if hour < 6 or hour >= 22:
        return 0
    if hour < 10:
        return 1
    if hour < 16:
        return 2
    return 3


def schedule(n_days, rng):
    home = []
    for d in range(n_days):
        day = np.ones(24, dtype=int)
        if d % 7 < 5:
            day[rng.integers(7, 10):rng.integers(17, 21)] = 0
        elif rng.random() < 0.7:
            start = rng.integers(10, 15)
            day[start:start + rng.integers(2, 6)] = 0
        home.extend(day)
    return np.array(home)


def sensors(home, rng):
    observations = []
    for h, present in enumerate(home):
        row = 0 if present else 1
        m = rng.choice(2, p=hmm.motion_prob[row])
        t = rng.choice(3, p=hmm.temp_prob[row])
        observations.append((m, t, period(h % 24)))
    return observations


def always_on(temp, belief, present, hour, Q):
    return 2


def thermostat(temp, belief, present, hour, Q):
    if temp < 21:
        return 2
    return 0


def q_hmm(temp, belief, present, hour, Q):
    return qlearning.choose(Q, temp, int(belief > 0.5), period(hour))


def q_true(temp, belief, present, hour, Q):
    return qlearning.choose(Q, temp, present, period(hour))


controllers = {
    "Тогтмол халаалт (үргэлж асаалттай)": always_on,
    "Тогтмол термостат (21°C)": thermostat,
    "Q-learning + HMM": q_hmm,
    "Q-learning + үнэн мэдээлэл": q_true,
}


def run(controller, home, beliefs, Q, seed, start_temp=18):
    rng = np.random.default_rng(seed)
    temp = start_temp
    temps, acts, rewards = [], [], []
    for h in range(len(home)):
        a = controller(temp, beliefs[h], home[h], h % 24, Q)
        temps.append(temp)
        acts.append(a)
        rewards.append(mdp.reward((temp, home[h], period(h % 24)), a))
        changes = list(mdp.effect(temp, a).keys())
        probs = list(mdp.effect(temp, a).values())
        temp = mdp.clamp(temp + changes[rng.choice(len(changes), p=probs)])
    return np.array(temps), np.array(acts), np.array(rewards)


def summary(home, temps, acts, rewards):
    energy = sum(mdp.energy[a] for a in acts)
    at_home = home == 1
    comfort = np.mean((temps[at_home] >= mdp.comfort_low) & (temps[at_home] <= mdp.comfort_high))
    cold = int(np.sum(temps < mdp.safe_low))
    return energy, comfort, cold, rewards.sum()


def week(seed=0, n_days=7):
    rng = np.random.default_rng(seed)
    home = schedule(n_days, rng)
    observations = sensors(home, rng)
    beliefs = hmm.forward(observations)[:, 0]
    return home, observations, beliefs


if __name__ == "__main__":
    Q = load_q()
    home, observations, beliefs = week()
    accuracy = np.mean((beliefs > 0.5) == (home == 1))
    print(f"HMM-ийн нарийвчлал (7 хоног): {accuracy:.3f}")
    print()
    print(f"{'Удирдлага':<36} {'Эрчим хүч':>10} {'Тав тух':>8} {'<16°C цаг':>10} {'Шагнал':>8}")
    for name, controller in controllers.items():
        temps, acts, rewards = run(controller, home, beliefs, Q, seed=1)
        energy, comfort, cold, total = summary(home, temps, acts, rewards)
        print(f"{name:<36} {energy:>10} {comfort:>8.1%} {cold:>10} {total:>8.0f}")
