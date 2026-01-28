from pathlib import Path
import os.path as osp
import yaml

with open(osp.join(osp.dirname(__file__), "../globals.yml"), "r") as stream:
    data = yaml.safe_load(stream)

(RESULTS_DIR, DATA_DIR, STATS_DIR, HPARAMS_DIR, KV_DIR, CACHE_FOLDER) = (
    Path(z)
    for z in [
        data["RESULTS_DIR"],
        data["DATA_DIR"],
        data["STATS_DIR"],
        data["HPARAMS_DIR"],
        data["KV_DIR"],
        data['CACHE_FOLDER']
    ]
)

REMOTE_ROOT_URL = data["REMOTE_ROOT_URL"]
