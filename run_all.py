"""Execute the six project notebooks in order. Run with python run_all.py."""
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def execute(path):
    """Use a fresh IPython process per notebook. No server or network is needed."""
    import nbformat
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    book = nbformat.read(path, as_version=4)
    cells = [cell for cell in book.cells if cell.cell_type == "code"]
    for i, cell in enumerate(cells, start=1):
        with capture_output() as capture:
            result = shell.run_cell(cell.source, store_history=False)
        if not result.success:
            print(f"{path.name}, code cell {i}", file=sys.stderr)
            result.raise_error()
        cell.execution_count = i
        cell.outputs = []
        for name, text in [("stdout", capture.stdout), ("stderr", capture.stderr)]:
            if text:
                cell.outputs.append(nbformat.v4.new_output("stream", name=name, text=text))
                if name == "stderr":
                    print(text, file=sys.stderr)
        for output in capture.outputs:
            cell.outputs.append(nbformat.v4.new_output(
                "display_data", data=output.data, metadata=output.metadata))
    nbformat.validate(book)
    nbformat.write(book, path)


if __name__ == "__main__":
    # Configure the command-line runner before IPython or Matplotlib imports.
    # A direct notebook run and each subprocess use the same non-GUI backend.
    os.environ.update(MPLBACKEND="Agg", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                      MKL_NUM_THREADS="1", LOKY_MAX_CPU_COUNT="1", PYTHONDONTWRITEBYTECODE="1")
    sys.dont_write_bytecode = True
    if len(sys.argv) == 2:
        execute(ROOT / sys.argv[1])
    elif len(sys.argv) == 1:
        files = sorted(ROOT.glob("0[1-6]_*.ipynb"))
        if len(files) != 6:
            raise FileNotFoundError("Expected project notebooks 01 through 06.")
        for path in files:
            print("Running", path.name, flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve()), path.name],
                           cwd=ROOT, check=True)
        print("All six notebooks completed. See Results/Optimizer_Comparison.csv.")
    else:
        raise SystemExit("Usage: python run_all.py [notebook.ipynb]")
