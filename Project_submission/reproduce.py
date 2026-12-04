"""Execute the project notebook in order and save its inline results."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
import os
import tempfile
from unittest.mock import patch

import nbformat as nb


def execute(notebook):
    import matplotlib
    matplotlib.use("Agg")

    context = {"__name__": "__main__"}
    for count, cell in enumerate((c for c in notebook.cells if c.cell_type == "code"), 1):
        print(f"Executing code cell {count}: {cell.source.splitlines()[0]}", flush=True)
        cell.execution_count = count
        cell.outputs = []
        streams = {"stdout": StringIO(), "stderr": StringIO()}

        def flush_streams():
            for name, stream in streams.items():
                if stream.getvalue():
                    cell.outputs.append(nb.v4.new_output("stream", name=name, text=stream.getvalue()))
                    stream.seek(0)
                    stream.truncate(0)

        def display(obj):
            flush_streams()
            data, metadata = {"text/plain": repr(obj)}, {}
            if hasattr(obj, "_repr_mimebundle_"):
                bundle = obj._repr_mimebundle_()
                if isinstance(bundle, tuple):
                    bundle, metadata = bundle
                data.update(bundle)
            if hasattr(obj, "_repr_html_"):
                html = obj._repr_html_()
                if html is not None:
                    data["text/html"] = html
            cell.outputs.append(nb.v4.new_output("display_data", data=data, metadata=metadata))

        # Refresh the notebook's bound display helper for each cell.
        if "display" in context:
            context["display"] = display
        with patch("IPython.display.display", display):
            with redirect_stdout(streams["stdout"]), redirect_stderr(streams["stderr"]):
                exec(compile(cell.source, f"notebook cell {count}", "exec"), context)
                flush_streams()


if __name__ == "__main__":
    package = Path(__file__).resolve().parent
    os.chdir(package)
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    path = package / "SP500_VIX_Analysis.ipynb"
    notebook = nb.read(path, as_version=4)
    with tempfile.TemporaryDirectory(prefix="stat4601-mpl-") as scratch:
        os.environ["MPLCONFIGDIR"] = scratch
        execute(notebook)
    nb.validate(notebook)
    nb.write(notebook, path)
    print(f"Executed notebook saved at {path}", flush=True)
