import json
with open('Vision.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)
with open('Vision.py', 'w', encoding='utf-8') as out:
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            out.write(''.join(cell['source']) + '\n\n')
