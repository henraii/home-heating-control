import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation, colors
from matplotlib.patches import Circle, Polygon, Rectangle
import mdp
import sim

seed = 0
Q = sim.load_q()
home, observations, beliefs, t_out = sim.week(seed)
smart_t, smart_a, _ = sim.run(sim.q_hmm, home, beliefs, t_out, Q, seed=seed + 100)
thermo_t, thermo_a, _ = sim.run(sim.thermostat, home, beliefs, t_out, Q, seed=seed + 100)
smart_e = np.cumsum([mdp.energy[a] for a in smart_a])
thermo_e = np.cumsum([mdp.energy[a] for a in thermo_a])
always_e = np.cumsum([mdp.energy[2]] * len(home))
n = len(home)
x = np.arange(n)

sky = ["#1d2340", "#f6c98b", "#bfe3ff", "#f4a261"]
heater_colors = ["#9aa5b1", "#f4a261", "#e63946"]
action_names = ["бууруулах", "хэвийн", "нэмэгдүүлэх"]
temp_cmap = plt.get_cmap("coolwarm")
temp_norm = colors.Normalize(14, 26)

fig = plt.figure(figsize=(15, 8.5))
fig.canvas.manager.set_window_title("Гэрийн халаалтын удирдлага")
grid = fig.add_gridspec(3, 2, width_ratios=[1, 1.7], hspace=0.35, wspace=0.12)
ax_house = fig.add_subplot(grid[:, 0])
ax_temp = fig.add_subplot(grid[0, 1])
ax_prob = fig.add_subplot(grid[1, 1], sharex=ax_temp)
ax_energy = fig.add_subplot(grid[2, 1], sharex=ax_temp)
fig.suptitle("Гэрийн халаалтын ухаалаг удирдлага: HMM + Q-learning", fontsize=16, fontweight="bold")

ax_house.set_xlim(0, 10)
ax_house.set_ylim(-3.2, 11.5)
ax_house.set_aspect("equal")
ax_house.axis("off")
background = Rectangle((0, 0.6), 10, 11, color=sky[0], zorder=0)
ax_house.add_patch(background)
ax_house.add_patch(Rectangle((0, -0.2), 10, 0.8, color="#e8eef3", zorder=1))
room = Rectangle((1, 0.6), 8, 6.4, ec="#333333", lw=2, zorder=2)
ax_house.add_patch(room)
ax_house.add_patch(Polygon([(0.4, 7), (5, 10.4), (9.6, 7)], color="#8d4b3a", zorder=3))
window = Rectangle((6.3, 4.2), 2, 1.8, ec="#333333", lw=2, zorder=3)
ax_house.add_patch(window)
ax_house.plot([7.3, 7.3], [4.2, 6], color="#333333", lw=2, zorder=4)
ax_house.plot([6.3, 8.3], [5.1, 5.1], color="#333333", lw=2, zorder=4)
ax_house.add_patch(Rectangle((1.6, 0.6), 1.4, 3.2, color="#6b4226", zorder=3))
heater = Rectangle((5.6, 1.0), 2.8, 1.1, ec="#333333", lw=1.5, zorder=3)
ax_house.add_patch(heater)
for fx in np.linspace(5.9, 8.1, 6):
    ax_house.plot([fx, fx], [1.05, 2.05], color="#333333", lw=1, zorder=4)
waves = []
for wx in [6.3, 7.0, 7.7]:
    wy = np.linspace(2.3, 3.6, 30)
    line, = ax_house.plot(wx + 0.12 * np.sin(wy * 9), wy, color="#e63946", lw=2, zorder=4)
    waves.append(line)
head = Circle((4.2, 4.3), 0.38, color="#2b2d42", zorder=5)
ax_house.add_patch(head)
body = [
    ax_house.plot([4.2, 4.2], [3.9, 2.4], color="#2b2d42", lw=5, zorder=5)[0],
    ax_house.plot([4.2, 3.6], [3.6, 2.9], color="#2b2d42", lw=4, zorder=5)[0],
    ax_house.plot([4.2, 4.8], [3.6, 2.9], color="#2b2d42", lw=4, zorder=5)[0],
    ax_house.plot([4.2, 3.8], [2.4, 1.0], color="#2b2d42", lw=4, zorder=5)[0],
    ax_house.plot([4.2, 4.6], [2.4, 1.0], color="#2b2d42", lw=4, zorder=5)[0],
]
away_text = ax_house.text(4.2, 2.6, "Гэрт хүн\nбайхгүй", ha="center", va="center", fontsize=11, color="#2b2d42", zorder=5)
sensor = Circle((8.5, 6.6), 0.22, ec="#333333", zorder=5)
ax_house.add_patch(sensor)
ax_house.text(8.5, 6.15, "PIR", ha="center", va="top", fontsize=8, zorder=5)
temp_text = ax_house.text(1.4, 6.3, "", fontsize=26, fontweight="bold", va="center", zorder=5)
clock_text = ax_house.text(5, 11.0, "", ha="center", fontsize=15, fontweight="bold")
info = ax_house.text(0.2, -0.6, "", fontsize=11.5, va="top", family="monospace")

for ax in [ax_temp, ax_prob, ax_energy]:
    ax.set_xlim(0, n)
    ax.set_xticks(range(0, n + 1, 24))
    ax.set_xticks(range(0, n + 1, 6), minor=True)
    ax.grid(alpha=0.3)
ax_energy.set_xticklabels([f"{sim.days[d % 7]}" for d in range(n // 24)] + [""], ha="left")
plt.setp(ax_temp.get_xticklabels(), visible=False)
plt.setp(ax_prob.get_xticklabels(), visible=False)

away_spans = []
start = None
for h in range(n + 1):
    if h < n and home[h] == 0 and start is None:
        start = h
    if (h == n or home[h] == 1) and start is not None:
        spans = [ax.axvspan(start, h, color="#8d99ae", alpha=0.18, lw=0) for ax in [ax_temp, ax_prob]]
        away_spans.append((start, h, spans))
        start = None

ax_temp.axhspan(mdp.comfort_low, mdp.comfort_high, color="#2a9d8f", alpha=0.15, label="тав тухтай (20–23°C)")
ax_temp.axhline(mdp.safe_low, color="#e63946", ls="--", lw=1, label="доод хязгаар (16°C)")
thermo_line, = ax_temp.plot([], [], color="#6c757d", ls="--", lw=1.5, label="термостат 21°C")
smart_line, = ax_temp.plot([], [], color="#d62828", lw=2.2, label="Q-learning + HMM")
ax_temp.set_ylim(13.5, 26.5)
ax_temp.set_ylabel("°C")
ax_temp.set_title("Өрөөний температур (саарал = гэрт хүн байхгүй)", fontsize=11, loc="left")
ax_temp.legend(loc="upper right", fontsize=8, ncol=2)

truth_line, = ax_prob.plot([], [], color="#2b2d42", lw=1.5, drawstyle="steps-post", label="үнэн төлөв")
belief_line, = ax_prob.plot([], [], color="#1d70b8", lw=2, label="HMM P(хүн байгаа)")
motion_dots, = ax_prob.plot([], [], "|", color="#2a9d8f", ms=8, label="хөдөлгөөн илэрсэн")
ax_prob.axhline(0.5, color="#999999", ls=":", lw=1)
ax_prob.set_ylim(-0.1, 1.15)
ax_prob.set_ylabel("магадлал")
ax_prob.set_title("HMM: гэрт хүн байгаа эсэхийн таамаглал", fontsize=11, loc="left")
ax_prob.legend(loc="upper right", fontsize=8, ncol=3)

always_energy, = ax_energy.plot([], [], color="#f4a261", ls=":", lw=2, label="тогтмол халаалт")
thermo_energy, = ax_energy.plot([], [], color="#6c757d", ls="--", lw=1.5, label="термостат 21°C")
smart_energy, = ax_energy.plot([], [], color="#d62828", lw=2.2, label="Q-learning + HMM")
ax_energy.set_ylim(0, always_e[-1] * 1.05)
ax_energy.set_ylabel("кВт·ц")
ax_energy.set_title("Нийт эрчим хүчний хэрэглээ", fontsize=11, loc="left")
ax_energy.legend(loc="upper left", fontsize=8)

cursors = [ax.axvline(0, color="#333333", lw=1) for ax in [ax_temp, ax_prob, ax_energy]]
motion_x = [h for h, o in enumerate(observations) if o[0] == 1]


def update(frame):
    h = frame % 24
    period = sim.period(h)
    t = smart_t[frame]
    a = smart_a[frame]
    present = home[frame] == 1

    background.set_color(sky[period])
    window.set_facecolor(sky[period])
    room.set_facecolor(temp_cmap(temp_norm(t)))
    heater.set_facecolor(heater_colors[a])
    for i, line in enumerate(waves):
        line.set_visible(i < a + (a == 2))
    head.set_visible(present)
    for part in body:
        part.set_visible(present)
    away_text.set_visible(not present)
    sensor.set_facecolor("#2a9d8f" if observations[frame][0] == 1 else "#d9d9d9")
    temp_text.set_text(f"{t}°C")
    clock_text.set_text(f"{sim.days[frame // 24 % 7]}  {h:02d}:00   ({mdp.periods[period]})")
    saving = 100 * (1 - smart_e[frame] / thermo_e[frame]) if thermo_e[frame] else 0
    saving_always = 100 * (1 - smart_e[frame] / always_e[frame])
    info.set_text(
        f"HMM P(хүн байгаа) : {beliefs[frame]:.2f}\n"
        f"Үнэн төлөв        : {'байгаа' if present else 'байхгүй'}\n"
        f"Q-learning үйлдэл : {action_names[a]}\n"
        f"Эрчим хүч         : {smart_e[frame]} кВт·ц\n"
        f"Термостатаас      : {saving:+.1f}% хэмнэлт\n"
        f"Тогтмол халаалтаас: {saving_always:+.1f}% хэмнэлт"
    )

    thermo_line.set_data(x[:frame + 1], thermo_t[:frame + 1])
    smart_line.set_data(x[:frame + 1], smart_t[:frame + 1])
    truth_line.set_data(x[:frame + 1], home[:frame + 1])
    belief_line.set_data(x[:frame + 1], beliefs[:frame + 1])
    shown = [m for m in motion_x if m <= frame]
    motion_dots.set_data(shown, [1.08] * len(shown))
    always_energy.set_data(x[:frame + 1], always_e[:frame + 1])
    thermo_energy.set_data(x[:frame + 1], thermo_e[:frame + 1])
    smart_energy.set_data(x[:frame + 1], smart_e[:frame + 1])
    for begin, end, spans in away_spans:
        for span in spans:
            span.set_visible(begin <= frame)
            span.set_width(min(frame + 1, end) - begin)
    for c in cursors:
        c.set_xdata([frame, frame])
    return []


anim = animation.FuncAnimation(fig, update, frames=n, interval=150, repeat=False)

if "--save" in sys.argv:
    anim.save("demo.mp4", writer=animation.FFMpegWriter(fps=8), dpi=100)
    anim.save("demo.gif", writer=animation.PillowWriter(fps=8), dpi=60)
else:
    plt.show()
