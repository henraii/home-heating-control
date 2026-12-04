import numpy as np

states = ["байгаа", "байхгүй"]
motion_names = ["хөдөлгөөнгүй", "хөдөлгөөнтэй"]
temp_names = ["буурсан", "тогтвортой", "өссөн"]
time_names = ["шөнө", "өглөө", "өдөр", "орой"]

start = np.array([0.5, 0.5])
trans = np.array([
    [0.9, 0.1],
    [0.15, 0.85],
])
motion_prob = np.array([
    [0.35, 0.65],
    [0.95, 0.05],
])
temp_prob = np.array([
    [0.2, 0.5, 0.3],
    [0.45, 0.45, 0.1],
])
time_prob = np.array([
    [0.35, 0.2, 0.1, 0.35],
    [0.1, 0.2, 0.55, 0.15],
])

smooth = 1.0

model = {"start": start, "trans": trans, "emit": [motion_prob, temp_prob, time_prob]}

guess = {
    "start": np.array([0.5, 0.5]),
    "trans": np.array([[0.7, 0.3], [0.3, 0.7]]),
    "emit": [
        np.array([[0.5, 0.5], [0.8, 0.2]]),
        np.array([[0.3, 0.4, 0.3], [0.35, 0.4, 0.25]]),
        np.array([[0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25]]),
    ],
}


def emission(obs, m=model):
    e = np.ones(2)
    for table, value in zip(m["emit"], obs):
        e = e * table[:, value]
    return e


def update(belief, obs, m=model):
    alpha = (belief @ m["trans"]) * emission(obs, m)
    return alpha / alpha.sum()


def forward(observations, m=model):
    alpha = m["start"] * emission(observations[0], m)
    alpha = alpha / alpha.sum()
    result = [alpha]
    for obs in observations[1:]:
        alpha = update(alpha, obs, m)
        result.append(alpha)
    return np.array(result)


def viterbi(observations, m=model):
    n = len(observations)
    delta = np.log(m["start"]) + np.log(emission(observations[0], m))
    back = np.zeros((n, 2), dtype=int)
    for i in range(1, n):
        scores = delta[:, None] + np.log(m["trans"])
        back[i] = scores.argmax(axis=0)
        delta = scores.max(axis=0) + np.log(emission(observations[i], m))
    path = [int(delta.argmax())]
    for i in range(n - 1, 0, -1):
        path.append(int(back[i][path[-1]]))
    return path[::-1]


def baum_welch(observations, m=guess, iterations=50, learn_emit=(0, 1, 2)):
    m = {"start": m["start"].copy(), "trans": m["trans"].copy(), "emit": [t.copy() for t in m["emit"]]}
    n = len(observations)
    history = []
    for _ in range(iterations):
        e = np.array([emission(obs, m) for obs in observations])
        alpha = np.zeros((n, 2))
        scale = np.zeros(n)
        alpha[0] = m["start"] * e[0]
        scale[0] = alpha[0].sum()
        alpha[0] /= scale[0]
        for t in range(1, n):
            alpha[t] = (alpha[t - 1] @ m["trans"]) * e[t]
            scale[t] = alpha[t].sum()
            alpha[t] /= scale[t]
        beta = np.ones((n, 2))
        for t in range(n - 2, -1, -1):
            beta[t] = m["trans"] @ (e[t + 1] * beta[t + 1]) / scale[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = np.zeros((2, 2))
        for t in range(n - 1):
            x = alpha[t][:, None] * m["trans"] * (e[t + 1] * beta[t + 1])[None, :]
            xi += x / x.sum()
        m["start"] = (gamma[0] + 0.01) / (gamma[0] + 0.01).sum()
        xi += smooth
        m["trans"] = xi / xi.sum(axis=1, keepdims=True)
        for k in learn_emit:
            table = m["emit"][k]
            values = np.array([obs[k] for obs in observations])
            for v in range(table.shape[1]):
                table[:, v] = gamma[values == v].sum(axis=0) + smooth
            table /= table.sum(axis=1, keepdims=True)
        history.append(np.log(scale).sum())
    return m, history


def sample(n, rng, m=model):
    hidden = []
    observations = []
    s = rng.choice(2, p=m["start"])
    for _ in range(n):
        hidden.append(s)
        observations.append(tuple(int(rng.choice(table.shape[1], p=table[s])) for table in m["emit"]))
        s = rng.choice(2, p=m["trans"][s])
    return hidden, observations


def accuracy(hidden, observations, m=model):
    return np.mean((forward(observations, m)[:, 0] > 0.5) == (np.array(hidden) == 0))


if __name__ == "__main__":
    example = [(1, 2, 0), (0, 1, 0), (0, 1, 1), (0, 0, 2), (0, 0, 2), (1, 1, 3), (1, 2, 3), (0, 1, 0)]
    probs = forward(example)
    path = viterbi(example)
    print(f"{'алхам':>5} | {'хөдөлгөөн':<13} {'температур':<11} {'цаг':<6} | {'P(байгаа)':>9} | Viterbi")
    for i, (mo, te, ti) in enumerate(example):
        print(f"{i + 1:>5} | {motion_names[mo]:<13} {temp_names[te]:<11} {time_names[ti]:<6} | {probs[i][0]:>9.3f} | {states[path[i]]}")

    rng = np.random.default_rng(0)
    hidden, observations = sample(1000, rng)
    hidden = np.array(hidden)
    decoded = np.array(viterbi(observations))
    motion_only = np.array([0 if mo == 1 else 1 for mo, _, _ in observations])
    print()
    print(f"Зөвхөн хөдөлгөөн мэдрэгч: {np.mean(motion_only == hidden):.3f}")
    print(f"HMM forward:              {accuracy(hidden, observations):.3f}")
    print(f"HMM Viterbi:              {np.mean(decoded == hidden):.3f}")

    learned, history = baum_welch(observations)
    print()
    print(f"Baum-Welch: log-likelihood {history[0]:.1f} -> {history[-1]:.1f}")
    print(f"{'':<22} {'гараар':>16} {'эхний таамаг':>16} {'сурсан':>16}")
    rows = [
        ("P(байгаа->байгаа)", trans[0, 0], guess["trans"][0, 0], learned["trans"][0, 0]),
        ("P(байхгүй->байхгүй)", trans[1, 1], guess["trans"][1, 1], learned["trans"][1, 1]),
        ("P(хөдөлгөөн|байгаа)", motion_prob[0, 1], guess["emit"][0][0, 1], learned["emit"][0][0, 1]),
        ("P(хөдөлгөөн|байхгүй)", motion_prob[1, 1], guess["emit"][0][1, 1], learned["emit"][0][1, 1]),
        ("P(өдөр|байхгүй)", time_prob[1, 2], guess["emit"][2][1, 2], learned["emit"][2][1, 2]),
    ]
    for name, a, b, c in rows:
        print(f"{name:<22} {a:>16.2f} {b:>16.2f} {c:>16.2f}")
    print(f"Нарийвчлал: эхний таамаг {accuracy(hidden, observations, guess):.3f}, сурсан {accuracy(hidden, observations, learned):.3f}")
