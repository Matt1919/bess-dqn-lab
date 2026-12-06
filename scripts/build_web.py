"""Package the same Python inference code for the browser demo."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'site'
OUT.mkdir(exist_ok=True)
files = []
for path in (ROOT / 'web').iterdir():
    if path.is_file():
        shutil.copyfile(path, OUT / path.name)
for folder, pattern in [('dqnlab', '*.py'), ('models/n3', '*.json'), ('data', '*.csv'),
                        ('data/examples', '*.csv')]:
    for source in (ROOT / folder).glob(pattern):
        relative = source.relative_to(ROOT)
        target = OUT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        files.append({'path': relative.as_posix(), 'sha256': hashlib.sha256(source.read_bytes()).hexdigest()})
(OUT / 'files.json').write_text(json.dumps(files, indent=2))
(OUT / '.nojekyll').write_text('')
print(f'Built browser demo at {OUT} with {len(files)} unmodified Python/data/model files.')
