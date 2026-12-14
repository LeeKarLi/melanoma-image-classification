"""Execute real notebook code on generated fixtures; never save outputs/results."""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'melanoma-matplotlib-smoke'))
import nbformat
import torch
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root));sys.path.insert(0, str(root / 'tests'))
from fixtures import make_data
from melanoma.training import ExperimentConfig
os.chdir(root)
torch.set_num_threads(2)
results=[]
for name in ['ResNet18.ipynb', 'DenseNet121.ipynb', 'EfficientNet-B0.ipynb']:
    notebook=nbformat.read(root / name, as_version=4)
    with tempfile.TemporaryDirectory(prefix='synthetic-notebook-check-') as directory:
        config_path,_=make_data(directory)
        namespace={'__name__':'__notebook_smoke__'}
        code_cells=[c.source for c in notebook.cells if c.cell_type=='code']
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(code_cells[0],name,'exec'),namespace)
            exec(compile(code_cells[1],name,'exec'),namespace)
            namespace['CONFIG_PATH']=config_path
            architecture=namespace['EXPERIMENT'].architecture
            namespace['EXPERIMENT']=ExperimentConfig(architecture,epochs=1,batch_size=2,pretrained=False)
            namespace['RUN_ID']='synthetic-notebook-'+architecture
            for code in code_cells[2:]:
                # Explicitly exercise the optional held-out path on fixtures too.
                exec(compile(code.replace('EVALUATE_TEST = False','EVALUATE_TEST = True'),name,'exec'),namespace)
            assert (namespace['run'].path / 'test.json').is_file()
            import matplotlib.pyplot as plt
            plt.close('all')
        results.append({'notebook':name,'code_cells_executed_in_order':len(code_cells),
                        'generated_fixtures_only':True,'pretrained_weights_downloaded':False,
                        'epoch_count_for_software_check':1,'optional_test_path_checked':True,
                        'outputs_saved_to_notebook':False,'real_data_result':False})
        print('PASS',name,flush=True)
print(json.dumps(results, indent=2))
