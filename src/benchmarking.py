# from https://github.com/vanderschaarlab/synthcity
import os
import json
import time
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import cloudpickle

from synthcity.plugins import Plugins
from synthcity.plugins.core.dataloader import SurvivalAnalysisDataLoader

from utils.reproduce import reproduce
from utils.directories import DATA_DIR, CKPT_DIR, META_DIR


def load_dataset(dataset):
    out_root = Path("../../data/datasets_real")
    preproc_path = out_root / (dataset+"_preprocessed.csv")
    df = pd.read_csv(preproc_path)
    duration_col = "duration"
    event_col = "event"
    T = df["duration"]
    time_horizons = np.linspace(T.min(), T.max(), num=5)[1:-1].tolist()

    return df, duration_col, event_col, time_horizons


def run_benchmarks(pluginlist, all_datasets, repeats, add_on_dataset: str = ""):
    for dataset in all_datasets:
        df, duration_col, event_col, time_horizons = load_dataset(dataset)

        # ---- folders ----
        ckpt_root = Path(CKPT_DIR) / (dataset + add_on_dataset)
        data_root = Path(DATA_DIR) / "datasets_syn" / (dataset + add_on_dataset)
        meta_root = Path(META_DIR) / (dataset + add_on_dataset)

        ckpt_root.mkdir(parents=True, exist_ok=True)
        data_root.mkdir(parents=True, exist_ok=True)
        meta_root.mkdir(parents=True, exist_ok=True)

        def save_checkpoint(path: Path, obj):
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with open(tmp, "wb") as f:
                cloudpickle.dump(obj, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)  # atomic replace to avoid partial writes

        def load_checkpoint(path: Path):
            with open(path, "rb") as f:
                return cloudpickle.load(f)

        def ckpt_path(plugin: str, seed: int) -> Path:
            return ckpt_root / f"{dataset}_{plugin}__seed{seed}.pkl"

        def manifest_path(plugin: str, seed: int) -> Path:
            return meta_root / f"{dataset}_{plugin}__seed{seed}.json"


        runtime_log = Path("runtime_log"+add_on_dataset+".txt")

        for plugin in pluginlist:
            for i in range(repeats):
                reproduce(i)  # seeding helper
                start = time.perf_counter()  # start timer

                kwargs = {"random_state": i}

                if plugin == "dpgan":
                    kwargs.update({
                        "epsilon": 8.0,
                        "delta": 1e-5,
                        "n_iter": 4000,
                        "generator_n_layers_hidden": 2,
                        "discriminator_n_layers_hidden": 2,
                        "generator_n_units_hidden": 256,
                        "discriminator_n_units_hidden": 256,
                        "lr": 0.0001,
                        "batch_size": 500,
                        "patience": 100,
                    })
                
                loader = SurvivalAnalysisDataLoader(
                    df,
                    target_column=event_col,
                    time_to_event_column=duration_col
                )

                ckpt = ckpt_path(plugin, i)
                manifest = manifest_path(plugin, i)

                if ckpt.exists():
                    generator = load_checkpoint(ckpt)
                    loaded = True
                else:
                    generator = Plugins().get(plugin, **kwargs)
                    generator.fit(loader)
                    save_checkpoint(ckpt, generator)
                    with open(manifest, "w") as f:
                        json.dump({
                            "plugin": plugin,
                            "seed": i,
                            "dataset": dataset,
                            "rows": int(len(df)),
                            "event_col": event_col,
                            "duration_col": duration_col,
                            "time": datetime.now(timezone.utc).isoformat(),
                            "generator_kwargs": kwargs
                        }, f, indent=2)
                    loaded = False
                syn = generator.generate(count=len(df)).dataframe()
                out_csv = data_root / f"{plugin}_seed{i}_{dataset}.csv"
                syn.to_csv(out_csv, index=False)

                runtime = time.perf_counter() - start
                with open(runtime_log, "a") as f:
                    f.write(f"{dataset},{plugin},seed={i},{'loaded' if loaded else 'trained'}:{runtime}\n")

                status = 'loaded' if loaded else 'trained'
                print(f"[{plugin} seed={i}] {status} -> {out_csv}")