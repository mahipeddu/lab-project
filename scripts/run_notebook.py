"""Execute a notebook headless and save it with its outputs, without Jupyter.

Fallback for environments without a Jupyter kernel / nbclient (with Jupyter, just "Run All").
Supports print output, ``display()`` of DataFrames/objects and matplotlib figures.

    python scripts/run_notebook.py agentic_early_validation.ipynb
"""
from __future__ import annotations

import base64
import contextlib
import io
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def main(path):
    nb_path = Path(path)
    nb = json.loads(nb_path.read_text())
    outputs: list = []

    def display(*objs):
        for o in objs:
            data = {"text/plain": str(o)}
            if hasattr(o, "to_html"):
                data["text/html"] = o.to_html()
                data["text/plain"] = o.to_string() if hasattr(o, "to_string") else str(o)
            elif hasattr(o, "_repr_markdown_"):
                data["text/markdown"] = o._repr_markdown_()
            outputs.append({"output_type": "display_data", "data": data, "metadata": {}})

    class Markdown:
        def __init__(self, s):
            self.s = s

        def _repr_markdown_(self):
            return self.s

        def __str__(self):
            return self.s

    ns = {"__name__": "__main__", "display": display, "Markdown": Markdown}
    count = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        count += 1
        src = "".join(cell["source"])
        code = "\n".join(l for l in src.splitlines()
                         if not l.lstrip().startswith(("%", "from IPython")))   # magics and IPython imports are provided
        outputs = []
        buf = io.StringIO()
        t0 = time.time()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(code, f"<cell {count}>", "exec"), ns)
            err = None
        except Exception as e:                                   # keep going, record the error like Jupyter does
            err = e
        text = buf.getvalue()
        cell_out = []
        if text:
            cell_out.append({"output_type": "stream", "name": "stdout", "text": text.splitlines(keepends=True)})
        cell_out += outputs
        for num in plt.get_fignums():
            fig = plt.figure(num)
            png = io.BytesIO()
            fig.savefig(png, format="png", dpi=100, bbox_inches="tight")
            cell_out.append({"output_type": "display_data", "metadata": {},
                             "data": {"image/png": base64.b64encode(png.getvalue()).decode(), "text/plain": "<Figure>"}})
        plt.close("all")
        if err is not None:
            tb = traceback.format_exception(type(err), err, err.__traceback__)
            cell_out.append({"output_type": "error", "ename": type(err).__name__, "evalue": str(err), "traceback": tb})
            print(f"cell {count}: ERROR {type(err).__name__}: {err}", file=sys.stderr)
        cell["outputs"] = cell_out
        cell["execution_count"] = count
        print(f"cell {count}: {time.time() - t0:.1f}s", file=sys.stderr)
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main(sys.argv[1])
