import json
nb = json.load(open('creditcard_phase2_last.ipynb', encoding='utf-8'))
for i, c in enumerate(nb['cells'][:30]):
    src = ''.join(c['source']) if isinstance(c['source'], list) else c['source']
    ct = c['cell_type']
    print(f'=== Cell {i} ({ct}) ===')
    print(src[:800])
    print()
