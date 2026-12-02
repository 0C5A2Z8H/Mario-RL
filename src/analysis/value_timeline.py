"""A memory-bounded synchronized trace of the value, action distribution, and NES frames."""

import numpy as np

from src.eval.video_recorder import ACTIONS


class Timeline:
    LANDMARKS = (40, 480, 1100, 1500, 2200, 2800, 3161)

    def __init__(self):
        self.values = []
        self.probs = []
        self.nearest = [None] * len(self.LANDMARKS)

    def add(self, decision):
        self.values.append(decision.value)
        self.probs.append(decision.probabilities)
        for i, target in enumerate(self.LANDMARKS):
            prev = self.nearest[i]
            if prev is None or abs(target - decision.x_pos) < abs(target - prev.x_pos):
                self.nearest[i] = decision
        self.last = decision

    def plot(self, path, title):
        import matplotlib.pyplot as plt

        samples = {item.step: item for item in [*self.nearest, self.last]}
        samples = [samples[key] for key in sorted(samples)]
        fig = plt.figure(figsize=(12, 6.5), layout="constrained")
        gs = fig.add_gridspec(3, len(samples), height_ratios=[1.3, 1, 1.3])
        for idx, item in enumerate(samples):
            ax = fig.add_subplot(gs[0, idx])
            ax.imshow(item.frame)
            ax.set_title(f"t={item.step}, x={item.x_pos}", fontsize=8)
            ax.axis("off")
        steps = np.arange(len(self.values))
        ax = fig.add_subplot(gs[1, :])
        ax.plot(steps, self.values, color="#226a83")
        ax.set_ylabel("V(s)")
        for item in samples:
            ax.axvline(item.step, color="grey", alpha=0.25)
        ax = fig.add_subplot(gs[2, :], sharex=ax)
        probs = np.array(self.probs)
        ax.stackplot(steps, *probs.T, labels=ACTIONS)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Action probability")
        ax.set_xlabel("Decision step")
        ax.legend(ncol=7, loc="upper center", fontsize=7)
        entropy_axis = ax.twinx()
        entropy_axis.plot(
            steps,
            -(probs * np.log(probs.clip(min=1e-10))).sum(1),
            color="black",
            linewidth=0.9,
        )
        entropy_axis.set_ylabel("Entropy (nats)")
        fig.suptitle(title)
        fig.savefig(path, dpi=300)
        plt.close(fig)
