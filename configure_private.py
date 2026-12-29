"""Materialize ignored local configuration from the committed templates."""
from pathlib import Path
from publication_private_config import resolve


def main():
    root = Path(__file__).resolve().parent
    for template in sorted(root.rglob('*.template')):
        if '.git' in template.parts:
            continue
        target = template.with_suffix('')
        target.write_text(resolve(template.read_text()))
        print(f'Configured {target.relative_to(root)}')


if __name__ == '__main__':
    main()
