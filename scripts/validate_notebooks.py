"""Validate notebook schema and Python syntax without executing any cells."""
import ast
from pathlib import Path

import nbformat

root = Path(__file__).resolve().parents[1]
paths = sorted(root.glob('*.ipynb')) + sorted((root / 'notebooks/legacy').glob('*.ipynb'))
for path in paths:
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == 'code':
            ast.parse(cell.source, filename=f'{path.name}:cell{index}')
            if cell.outputs or cell.execution_count is not None:
                raise ValueError(f'Saved output or execution counter in {path.name}:cell{index}')
print(f'Validated schema, Python syntax and cleared outputs: {len(paths)} notebooks')
