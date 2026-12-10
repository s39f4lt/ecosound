import json
from pathlib import Path
from types import ModuleType


def load_cells(notebook_name: str, *cell_ids: str) -> ModuleType:
    """Загрузить нужные для тестов ячейки без запуска всего ноутбука."""
    # Ищем ноутбук относительно файла тестов, чтобы запуск не зависел от рабочей папки.
    path = Path(__file__).resolve().parents[1] / "jupyter-notebooks" / notebook_name
    notebook = json.loads(path.read_text(encoding="utf-8"))

    # Идентификаторы ячеек позволяют выбирать их независимо от положения в ноутбуке.
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    # Общее пространство имён позволяет ячейкам использовать определения предыдущих.
    namespace = ModuleType(path.stem)

    # Порядок задаёт тест. Путь и идентификатор помогают найти ячейку при ошибке.
    for cell_id in cell_ids:
        code = "".join(cells[cell_id]["source"])
        exec(compile(code, f"{path}:{cell_id}", "exec"), vars(namespace))

    # Тесты обращаются к загруженным функциям через атрибуты модуля.
    return namespace
