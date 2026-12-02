"""Load experiment logs and select checkpoints by run identity."""

import json
from pathlib import Path

import pandas as pd

MAIN = ["main_ddqn", "main_rainbow", "main_a2c", "main_ppo"]
DQN = ["diag_vanilla_dqn", *MAIN[:2]]
CURIOSITY = ["diag_ppo_sparse", "diag_icm_sparse", "diag_icm_pure"]
MULTI = ["multi_ppo_nature", "multi_ppo_impala"]
LABELS = {
    "main_ddqn": "Double DQN",
    "main_rainbow": "Rainbow-lite",
    "main_a2c": "A2C",
    "main_ppo": "PPO",
    "diag_vanilla_dqn": "Vanilla DQN",
    "diag_ppo_raw_rew": "PPO raw",
    "diag_ppo_fixed": "PPO fixed",
    "diag_ppo_sparse": "PPO sparse",
    "diag_icm_sparse": "ICM sparse",
    "diag_icm_pure": "ICM pure",
    "multi_ppo_nature": "NatureCNN",
    "multi_ppo_impala": "IMPALA",
}


def logs(root):
    records = []
    for file in sorted((Path(root) / "outputs").rglob("*.jsonl")):
        with file.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if "run_id" in row:
                    records.append(row)
    if not records:
        raise ValueError("No experiment JSONL rows found")
    return pd.DataFrame(records)


def final_evals(data):
    selected = data.loc[(data.kind == "eval") & data["offline"].eq(True)]
    if selected.empty:
        raise ValueError("Offline evaluation rows are required")
    return selected.sort_values("step").drop_duplicates(
        ["run_id", "seed", "stage", "protocol"], keep="last"
    )


def checkpoint(root, run_id, filename="final.pt"):
    directory = Path(root) / "checkpoints"
    paths = sorted(
        p
        for p in directory.rglob(filename)
        if any(
            part == run_id or part.startswith(run_id + "_")
            for part in p.relative_to(directory).parts[:-1]
        )
    )
    if not paths:
        raise FileNotFoundError(f"No {filename} for {run_id} under {directory}")
    return paths[0]
