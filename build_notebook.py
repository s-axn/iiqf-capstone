"""Assemble the cell-marked source files into capstone.ipynb (markdown cells = '# %% [markdown]' blocks)."""
import nbformat as nbf, re, sys
FILES = ["p1_data_indicators", "p2_ml_explain", "p3_neural", "p4_forecast", "p5_portfolio_reco", "p6_agents", "p7_conclusions"]
nb = nbf.v4.new_notebook(); nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
for f in FILES:
    src = open(f"src/{f}.py").read()
    for blk in re.split(r"(?m)^# %%", src)[1:]:
        head, _, body = blk.partition("\n")
        if "[markdown]" in head:
            nb.cells.append(nbf.v4.new_markdown_cell("\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.rstrip().split("\n"))))
        elif body.strip():
            nb.cells.append(nbf.v4.new_code_cell(body.strip("\n")))
nbf.write(nb, "capstone.ipynb"); print("cells:", len(nb.cells))
