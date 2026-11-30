"""Explicit execution-only continuation with immutable learning semantics."""
from pathlib import Path
from copy import deepcopy
import tomllib


def validate_execution_change(previous, current):
    original = deepcopy({key: value for key, value in previous.items() if key != 'files'})
    proposed = deepcopy({key: value for key, value in current.items() if key != 'files'})
    for value in (original, proposed):
        value['settings'].pop('execution', None)
        value['settings'].get('diagnostics', {}).pop('enabled', None)
    if original != proposed:
        raise ValueError('Execution continuation must preserve data, model, loss, optimizer and batch settings.')
    before, after = previous['files'], current['files']
    changes = {name: dict(before=before.get(name), after=after.get(name))
               for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    directory = Path(__file__).resolve().parent
    execution_files = {str(directory/name) for name in
        ('training.py', 'features.py', 'config.py', 'continuation.py')}
    # The run TOML may change only its already-validated execution section.
    execution_files.update(name for name in changes if Path(name).suffix == '.toml'
        and Path(name).is_file() and tomllib.loads(Path(name).read_text()) == current['settings'])
    if set(changes)-execution_files:
        raise ValueError('Execution continuation cannot replace model, decoder, labels or loss implementations.')
    return dict(kind='execution_optimization', changed_files=changes,
                execution_before=previous['settings'].get('execution', {}),
                execution_after=current['settings'].get('execution', {}),
                diagnostics_before=previous['settings'].get('diagnostics', {}),
                diagnostics_after=current['settings'].get('diagnostics', {}),
                preserved='model, optimizer, sampler, random states, progress, labels, loss and batch size')
