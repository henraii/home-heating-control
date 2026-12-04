from pathlib import Path
import numpy as np
import mdp
import hmm
import qlearning

days = ["Даваа", "Мягмар", "Лхагва", "Пүрэв", "Баасан", "Бямба", "Ням"]
q_file = Path(__file__).parent / "q_table.npy"
threshold = 0.3
safe_high = 25
window_drop = 2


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


def out_level(t_out):
    return 1 if t_out < (mdp.out_temp[0] + mdp.out_temp[1]) / 2 else 0


def weather(n_days, rng):
    t_out = []
    for d in range(n_days):
        base = rng.uniform(-26, -14)
        for h in range(24):
            t_out.append(base + 6 * np.cos(2 * np.pi * (h - 15) / 24))
    return np.array(t_out)


def schedule(n_days, rng, kind="day"):
    home = np.ones(n_days * 24, dtype=int)
    for d in range(n_days):
        if d % 7 < 5 and kind == "day":
            home[24 * d + rng.integers(7, 10):24 * d + rng.integers(17, 21)] = 0
        elif d % 7 < 5 and kind == "night":
            home[24 * d + rng.integers(20, 23):24 * (d + 1) + rng.integers(7, 10)] = 0
        elif rng.random() < 0.7:
            start = 24 * d + rng.integers(10, 15)
            home[start:start + rng.integers(2, 6)] = 0
    return home


def sensors(home, rng, miss=0.0):
    observations = []
    for h, present in enumerate(home):
        row = 0 if present else 1
        motion = hmm.motion_prob[row][1] * (1 - miss if present else 1)
        m = int(rng.random() < motion)
        t = rng.choice(3, p=hmm.temp_prob[row])
        observations.append((m, t, period(h % 24)))
    return observations


def always_on(temp, belief, hour, out, Q):
    return 2


def thermostat(temp, belief, hour, out, Q):
    if temp < 21:
        return 2
    return 0


def q_hmm(temp, belief, hour, out, Q):
    return qlearning.choose(Q, temp, int(belief > threshold), period(hour), out)


controllers = {
    "Тогтмол халаалт (үргэлж асаалттай)": always_on,
    "Тогтмол термостат (21°C)": thermostat,
    "Q-learning + HMM": q_hmm,
}


def safety(temp, action):
    if temp <= mdp.safe_low:
        return 2, "доод хязгаар"
    if temp >= safe_high:
        return 0, "дээд хязгаар"
    return action, None


class House:
    def __init__(self, controller, Q, seed, start_temp=18, online=False, alpha=0.1, epsilon=0.02):
        self.controller = controller
        self.Q = Q.copy() if online else Q
        self.rng = np.random.default_rng(seed)
        self.temp = start_temp
        self.energy = 0
        self.online = online
        self.alpha = alpha
        self.epsilon = epsilon
        self.last = None
        self.guard = controller is q_hmm

    def step(self, hour, present, belief, t_out, manual=None, window=False):
        out = out_level(t_out)
        state = (self.temp, int(belief > threshold), period(hour), out)
        action = self.controller(self.temp, belief, hour, out, self.Q)
        if self.online and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(len(mdp.actions)))
        reason = "бодлого"
        if manual is not None:
            action, reason = manual, "гараар"
        if self.guard:
            action, alarm = safety(self.temp, action)
            if alarm:
                reason = alarm
        r = mdp.reward((self.temp, present, period(hour), out), action)
        if self.online and self.last is not None:
            s, a, last_r = self.last
            qlearning.learn(self.Q, qlearning.index(s), a, last_r, qlearning.index(state), self.alpha)
        self.last = (state, action, r)
        temp = self.temp
        changes = list(mdp.effect(self.temp, action, t_out).items())
        dt = changes[self.rng.choice(len(changes), p=[c[1] for c in changes])][0]
        if window:
            dt -= window_drop
        self.temp = mdp.clamp(self.temp + dt)
        self.energy += mdp.energy[action]
        return {"temp": temp, "action": action, "reward": r, "reason": reason, "state": state}


def run(controller, home, beliefs, t_out, Q, seed, online=False, house=None):
    house = house or House(controller, Q, seed, online=online)
    temps, acts, rewards = [], [], []
    for h in range(len(home)):
        info = house.step(h % 24, home[h], beliefs[h], t_out[h])
        temps.append(info["temp"])
        acts.append(info["action"])
        rewards.append(info["reward"])
    return np.array(temps), np.array(acts), np.array(rewards)


def summary(home, temps, acts, rewards):
    energy = sum(mdp.energy[a] for a in acts)
    at_home = home == 1
    comfort = np.mean((temps[at_home] >= mdp.comfort_low) & (temps[at_home] <= mdp.comfort_high))
    cold = int(np.sum(temps < mdp.safe_low))
    return energy, comfort, cold, rewards.sum()


def routine(observations, m):
    path = 1 - np.array(hmm.viterbi(observations, m))
    leave, arrive = np.ones(4), np.ones(4)
    home_n, away_n = np.full(4, 4.0), np.full(4, 4.0)
    for i in range(len(path) - 1):
        h = period(i % 24)
        if path[i] == 1:
            home_n[h] += 1
            leave[h] += path[i + 1] == 0
        else:
            away_n[h] += 1
            arrive[h] += path[i + 1] == 1
    return list(leave / home_n), list(arrive / away_n)


def adapt(Q, seed, learn, weeks_day=4, weeks_night=8, retrain=5000):
    leave, arrive = list(mdp.leave), list(mdp.arrive)
    house = House(q_hmm, Q.copy(), seed)
    m = hmm.model
    history = []
    results = []
    for w in range(weeks_day + weeks_night):
        kind = "day" if w < weeks_day else "night"
        home, observations, _, t_out = week(5000 + 100 * seed + w, kind=kind, m=m)
        beliefs = hmm.forward(observations, m)[:, 0]
        temps, acts, rewards = run(q_hmm, home, beliefs, t_out, house.Q, 0, house=house)
        accuracy = np.mean((beliefs > threshold) == (home == 1))
        results.append(summary(home, temps, acts, rewards) + (accuracy,))
        history += observations
        if learn:
            m, _ = hmm.baum_welch(history[-336:], m, 20, learn_emit=(2,))
            mdp.leave, mdp.arrive = routine(history[-336:], m)
            house.Q, _ = qlearning.train(w, house.Q, retrain)
    mdp.leave, mdp.arrive = leave, arrive
    return np.array(results, dtype=float)


def week(seed=0, n_days=7, kind="day", miss=0.0, m=hmm.model):
    rng = np.random.default_rng(seed)
    home = schedule(n_days, rng, kind)
    observations = sensors(home, rng, miss)
    t_out = weather(n_days, rng)
    beliefs = hmm.forward(observations, m)[:, 0]
    return home, observations, beliefs, t_out


if __name__ == "__main__":
    Q = load_q()
    home, observations, beliefs, t_out = week()
    accuracy = np.mean((beliefs > threshold) == (home == 1))
    print(f"HMM-ийн нарийвчлал (7 хоног): {accuracy:.3f}")
    print(f"Гадна температур: {t_out.min():.0f}..{t_out.max():.0f}°C")
    print()
    print(f"{'Удирдлага':<36} {'Эрчим хүч':>10} {'Тав тух':>8} {'<16°C цаг':>10} {'Шагнал':>8}")
    for name, controller in controllers.items():
        temps, acts, rewards = run(controller, home, beliefs, t_out, Q, seed=1)
        energy, comfort, cold, total = summary(home, temps, acts, rewards)
        print(f"{name:<36} {energy:>10} {comfort:>8.1%} {cold:>10} {total:>8.0f}")
