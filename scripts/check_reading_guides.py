"""Run the introductory guides with public records only, without private inputs."""
import contextlib
import hashlib
import io
import os
from pathlib import Path
import shutil
import tempfile

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['ResNet18.ipynb', 'DenseNet121.ipynb', 'EfficientNet-B0.ipynb']


def file_hashes(folder):
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in folder.rglob('*') if p.is_file()}


previous_directory = Path.cwd()
try:
    with tempfile.TemporaryDirectory(prefix='public-reading-guides-') as directory:
        public = Path(directory)
        # Deliberately omit configs, model code, images, CSV labels and checkpoints.
        shutil.copytree(ROOT / 'experiments', public / 'experiments')
        for name in NAMES:
            shutil.copy2(ROOT / name, public / name)
        before = file_hashes(public)
        os.chdir(public)
        for name in NAMES:
            notebook = nbformat.read(public / name, as_version=4)
            assert notebook.metadata['portfolio_role'] == 'read-only-recorded-result-guide'
            namespace = {'__name__': '__reading_guide_check__'}
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                for cell in notebook.cells:
                    if cell.cell_type == 'code':
                        exec(compile(cell.source, name, 'exec'), namespace)
            assert len(namespace['history']) == 5
            assert len(namespace['results']) == 3
            assert namespace['validation']['source_split'] == 'validation'
            print('PASS public-record-only guide:', name)
        assert before == file_hashes(public), 'A reading guide changed public files'
finally:
    os.chdir(previous_directory)

print('All guides ran without private inputs, training or changes to saved files.')
