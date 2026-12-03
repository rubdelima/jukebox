"""Aplicado pelo comando Jupyter documentado no README."""


def strip_notebook_outputs(model, **kwargs):
    if model.get("type") != "notebook":
        return
    content = model["content"]
    content.get("metadata", {}).pop("widgets", None)
    for cell in content.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


c = get_config()  # noqa: F821 — fornecido pelo Jupyter
c.FileContentsManager.pre_save_hook = strip_notebook_outputs
