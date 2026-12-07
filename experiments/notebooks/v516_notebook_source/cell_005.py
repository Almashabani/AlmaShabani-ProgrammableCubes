
import json
import ast
from pathlib import Path

print("=== CONSTRUCTION PHASE RECOVERY ===")

notebooks = list(
    Path("/kaggle/input").rglob("__notebook__.ipynb")
)

print("\n=== AVAILABLE NOTEBOOKS ===")

for path in notebooks:

    print("Notebook:", path)

    try:
        nb = json.loads(
            path.read_text(encoding="utf-8")
        )

        print("Cells:", len(nb.get("cells", [])))

    except Exception as e:
        print("ERROR:", str(e))


print("\n=== CONSTRUCTION FUNCTIONS ===")

wanted = {
    "universal_solver",
    "universal_construction",
    "reconstruct",
    "try_construction"
}

for path in notebooks:

    try:

        nb = json.loads(
            path.read_text(encoding="utf-8")
        )

        for i, cell in enumerate(nb.get("cells", [])):

            if cell.get("cell_type") != "code":
                continue

            source = "".join(cell.get("source", []))

            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue

            for node in ast.walk(tree):

                if not isinstance(node, ast.FunctionDef):
                    continue

                if node.name not in wanted:
                    continue

                print("\n" + "=" * 60)
                print("Notebook:", path)
                print("CELL:", i)
                print("FUNCTION:", node.name)
                print("=" * 60)

                function_source = ast.get_source_segment(
                    source, node
                )

                print(function_source)

    except Exception as e:

        print("ERROR:", path, str(e))


print("\n=== CORE MODULE FUNCTIONS ===")

ROOT = Path("/kaggle/working/twocube_official_test")

for filename in [
    "cube_core.py",
    "route_planner.py",
    "coupled_planner.py"
]:

    path = ROOT / filename

    if not path.exists():
        print("MISSING:", filename)
        continue

    print("\nMODULE:", filename)

    tree = ast.parse(path.read_text())

    for node in tree.body:

        if isinstance(node, ast.FunctionDef):

            print(
                node.name,
                "(" + ast.unparse(node.args) + ")"
            )

        elif isinstance(node, ast.ClassDef):

            print("CLASS:", node.name)

            for method in node.body:

                if isinstance(method, ast.FunctionDef):

                    print(
                        "  ",
                        method.name,
                        "(" + ast.unparse(method.args) + ")"
                    )

print("\n=== CONSTRUCTION RECOVERY COMPLETED ===")