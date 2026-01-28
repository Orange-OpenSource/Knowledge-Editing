from collections import defaultdict
import os.path as osp
import os
import yaml

ROOT_FOLDER = osp.dirname(__file__)
HPARAMS_FOLDER = osp.join(ROOT_FOLDER, "hparams")
AVAILABLE_EDITORS = defaultdict(list)

for root, current_folder, files in os.walk(HPARAMS_FOLDER):
    for f in files:
        if f == 'config.yaml' or not f.endswith('.yaml'):
            continue
        algo_name = osp.split(root)[1]
        with open(osp.join(root, f), 'rb') as yaml_file:
            try:
                model_name = yaml.safe_load(yaml_file).get('model_name')
            except yaml.YAMLError:
                model_name = None
                print('[EasyEdit:HPARAMS_LOADING_WARNING] %s Skipped because of parsing error!' % osp.join(algo_name, f))

        if model_name:
            AVAILABLE_EDITORS[algo_name].append(model_name)

EASYEDIT_GLOBAL_PATH = os.environ.get('EASYEDIT_GLOBAL_PATH', './')
EASYEDIT_LOG_PATH = os.environ.get('EASYEDIT_LOG_PATH', osp.join(EASYEDIT_GLOBAL_PATH, 'logs'))
EASYEDIT_ARCHIVE_PATH = os.environ.get('EASYEDIT_ARCHIVE_PATH', EASYEDIT_GLOBAL_PATH)
EASYEDIT_DATA_PATH = os.environ.get('EASYEDIT_DATA_PATH', osp.join(EASYEDIT_GLOBAL_PATH, 'data'))
