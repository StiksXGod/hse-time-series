"""Execute the full notebook with the current Python, without a Jupyter server."""

import argparse
import os

import nbformat

from homework_1.scripts.run_notebook import execute_inprocess
from homework_5.config import HERE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Refit all seeds even if weights exist")
    args = parser.parse_args()
    cache = HERE / ".cache"
    cache.mkdir(exist_ok=True)
    os.environ.update(
        MPLBACKEND="Agg", MPLCONFIGDIR=str(cache / "matplotlib"), IPYTHONDIR=str(cache / "ipython"),
        PYDEVD_DISABLE_FILE_VALIDATION="1", HW5_TRAIN=str(int(args.train)),
    )
    # Build the font cache outside the notebook on a clean machine.
    from matplotlib import font_manager
    font_manager.findfont("DejaVu Sans")

    path = HERE / "analysis.ipynb"
    notebook = nbformat.read(path, as_version=4)
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    for cell in code:
        cell.outputs = []
        cell.execution_count = None
    execute_inprocess(notebook, HERE)
    outputs = [out for cell in code for out in cell.outputs]
    figures = sum("image/png" in out.get("data", {}) for out in outputs)
    assert [cell.execution_count for cell in code] == list(range(1, len(code) + 1))
    assert figures >= 8 and not any(out.output_type == "error" for out in outputs)
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Executed {len(code)} cells and {figures} figures in {path.name}")


if __name__ == "__main__":
    main()
