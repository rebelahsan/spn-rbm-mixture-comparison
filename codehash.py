"""Hash the executable content of a .py file, ignoring docstrings and comments."""
import ast, hashlib, sys, pathlib

def strip_docstrings(tree):
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef)):
            body = node.body
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                node.body = body[1:] or [ast.Pass()]
    return tree

for f in sorted(sys.argv[1:]):
    src = pathlib.Path(f).read_text()
    code = ast.unparse(strip_docstrings(ast.parse(src)))   # comments are gone too
    print(f"{hashlib.sha256(code.encode()).hexdigest()[:16]}  {f}")
