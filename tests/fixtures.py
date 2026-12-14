"""Generated test fixtures only; these are not medical or project data."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def make_data(root):
    root = Path(root)
    images = root / 'images'
    images.mkdir()
    config = {'image_root': str(images), 'run_root': str(root / 'runs')}
    counter = 0
    for split, filename in [('train', 'train.csv'), ('validation', 'val.csv'), ('test', 'test.csv')]:
        rows = []
        for target in [0, 1, 0, 1] if split == 'train' else [0, 1]:
            name = f'fixture_{counter}'
            array = np.random.default_rng(counter).integers(0, 256, (24, 24, 3), dtype=np.uint8)
            Image.fromarray(array).save(images / (name + '.png'))
            rows.append({'image_name': name, 'patient_id': f'group_{counter}', 'target': target})
            counter += 1
        path = root / filename
        pd.DataFrame(rows).to_csv(path, index=False)
        config[split + '_csv'] = str(path)
    config_path = root / 'local.json'
    config_path.write_text(json.dumps(config))
    return config_path, config
