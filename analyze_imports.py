#!/usr/bin/env python3
import os, ast, sys
root = os.path.abspath('src/quantum_finance')
required = set()
entry_points = [
    os.path.join(root, 'api', 'app.py'),
    os.path.join(root, 'pipelines', 'quantum_pipeline.py'),
    os.path.join(root, 'pipelines', 'classical_pipeline.py')
]

def visit(node, imports):
    for child in ast.iter_child_nodes(node):
        if isinstance(child, ast.Import):
            for alias in child.names:
                imports.add(alias.name.split('.')[0])
        elif isinstance(child, ast.ImportFrom):
            if child.module:
                imports.add(child.module.split('.')[0])
        visit(child, imports)

def gather(path):
    with open(path, 'r', encoding='utf-8') as f:
        tree = ast.parse(f.read(), filename=path)
    imports = set()
    visit(tree, imports)
    return imports

# BFS over modules
queue = list(entry_points)
while queue:
    cur = queue.pop()
    if not os.path.isfile(cur):
        continue
    rel = os.path.relpath(cur, start='.')
    required.add(rel)
    import_names = gather(cur)
    for name in import_names:
        # find matching file in src
        for dirpath, _, filenames in os.walk('src'):
            for fn in filenames:
                if fn == f"{name}.py":
                    candidate = os.path.join(dirpath, fn)
                    if os.path.abspath(candidate) not in required:
                        queue.append(candidate)

print('\n'.join(sorted(required)))
