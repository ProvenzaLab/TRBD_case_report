"""Check tracked publication files for calendar values and research artifacts."""
import ast
import hashlib
import io
from pathlib import Path
import re
import subprocess
import sys
import tokenize

ROOT = Path(__file__).resolve().parents[1]
MONTH = r'(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)'
CALENDAR = re.compile(
    r'(?<!\d)(?:18|19|20)\d{2}[-_/.](?:1[0-2]|0?[1-9])[-_/.](?:3[01]|[12]\d|0?[1-9])(?!\d)'
    r'|(?<!\d)(?:19|20)\d{6}(?:T\d{6})?(?!\d)'
    rf'|\b{MONTH}\.?\s+\d{{1,2}}(?:\s+\d{{1,2}}:\d{{2}}:\d{{2}})?(?:,?\s+(?:19|20)\d{{2}})?\b'
    rf'|\b{MONTH}\.?\s+(?:19|20)\d{{2}}\b'
    r'|(?<!\d)\d{1,2}[/.]\d{1,2}[/.](?:19|20)\d{2}(?!\d)'
    r'|(?<!\d)(?:19|20)\d{2}-\d{2}(?![-\d])'
    r'|\b\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?\b', re.I)
# The user explicitly requested this public paper reference in README.md.
PUBLICATION_LINK_SHA256 = 'a0ea6a32d62443b015e57aba157bb1ac48b46e62ca84c0aa3aa8033e51b385f2'
BLOCKED_SUFFIXES = {'.csv', '.xlsx', '.docx', '.pdf', '.png', '.jpg', '.jpeg', '.pkl', '.parquet', '.parq', '.npz', '.npy', '.wav', '.mp3', '.mp4', '.log'}
BLOCKED_PARTS = {'metadata', 'manuscript', 'data', 'results', 'analysis_results', 'pipeline_work', 'preprocessed', 'refit_results', 'figures', 'tables'}


def inspect(relative, raw):
    problems = []
    path = Path(relative)
    if path.suffix.lower() in BLOCKED_SUFFIXES or BLOCKED_PARTS.intersection(path.parts):
        problems.append('research artifact')
    if CALENDAR.search(relative):
        problems.append('calendar value in filename')
    try:
        text = raw.decode('utf-8')
    except UnicodeDecodeError:
        return problems + ['binary file']
    if path.suffix == '.py':
        tree = ast.parse(text, filename=relative)
        strings = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)]
        strings += [t.string for t in tokenize.generate_tokens(io.StringIO(text).readline) if t.type == tokenize.COMMENT]
        # Inspect literals and comments so array slices are not mistaken for times.
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, int) and re.fullmatch(r'(?:19|20)\d{6}', str(node.value)):
                problems.append('calendar-shaped numeric literal')
            if isinstance(node, ast.Call) and len(node.args) >= 3:
                name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, 'attr', '')
                if name in {'date', 'datetime', 'Timestamp'} and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int):
                    problems.append('literal calendar constructor')
    else:
        if relative == 'README.md':
            text = re.sub(r'https://[^\s)]+', lambda m: '' if hashlib.sha256(m.group().encode()).hexdigest() == PUBLICATION_LINK_SHA256 else m.group(), text)
        strings = [text]
    if any(CALENDAR.search(value) for value in strings):
        problems.append('calendar value or timestamp in content')
    return problems


def main():
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    failures = []
    count = 0
    for relative in filter(None, paths):
        # Check exactly the staged content intended for publication.
        raw = subprocess.check_output(['git', 'show', ':' + relative], cwd=ROOT)
        count += 1
        issues = inspect(relative, raw)
        if issues:
            failures.append((relative, issues))
    for relative, issues in failures:
        print(f'{relative}: {", ".join(issues)}')
    print(f'{count} staged files checked; {len(failures)} failed')
    return bool(failures)


if __name__ == '__main__':
    sys.exit(main())
