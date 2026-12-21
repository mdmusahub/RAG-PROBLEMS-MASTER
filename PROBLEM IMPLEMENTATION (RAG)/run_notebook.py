import os
import nbformat
from nbclient import NotebookClient

working_dir = os.path.dirname(os.path.abspath(__file__))
nb_path = os.path.join(working_dir, "controlled_rag_proof.ipynb")

print(f"Loading notebook {nb_path}...", flush=True)
with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

print(f"Total cells to execute: {len(nb.cells)}", flush=True)

client = NotebookClient(
    nb,
    timeout=600,
    kernel_name="python3",
    resources={"metadata": {"path": working_dir}}
)

print("Executing notebook...", flush=True)
client.execute()

print("Saving executed notebook...", flush=True)
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print("Notebook execution finished successfully!", flush=True)
