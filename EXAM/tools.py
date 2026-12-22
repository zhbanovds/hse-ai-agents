"""Read-only Pandas tools and their Function Calling schemas."""

import json
import math
from typing import Any

import pandas as pd

OPERATIONS = ["sum", "mean", "count", "min", "max", "median"]
COMPARISONS = ["eq", "ne", "gt", "lt", "ge", "le"]


def check_columns(data: pd.DataFrame, columns: list[str], numeric: bool = False) -> None:
    if not isinstance(columns, list) or not columns or any(not isinstance(c, str) for c in columns):
        raise ValueError("Укажите непустой список названий столбцов.")
    if len(set(columns)) != len(columns):
        raise ValueError("Названия столбцов не должны повторяться.")
    for column in columns:
        if column not in data.columns:
            raise ValueError(f"Столбец «{column}» отсутствует.")
        if numeric and not pd.api.types.is_numeric_dtype(data[column]):
            raise ValueError(f"Столбец «{column}» должен быть числовым.")


def check_limit(limit: int) -> None:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit должен быть целым числом от 1 до 100.")


def records(data: pd.DataFrame) -> list[dict]:
    """Convert Pandas values and missing data to JSON-compatible values."""
    return json.loads(data.to_json(orient="records", date_format="iso", force_ascii=False))


def get_dataset_info(data: pd.DataFrame) -> dict:
    """Return dataset structure and missing-value counts."""
    return {
        "rows": len(data), "columns_count": len(data.columns),
        "columns": list(data.columns),
        "dtypes": data.dtypes.astype(str).to_dict(),
        "missing": data.isna().sum().astype(int).to_dict(),
    }


def get_summary_statistics(data: pd.DataFrame, columns: list[str]) -> dict:
    """Calculate descriptive statistics for numeric columns."""
    check_columns(data, columns, numeric=True)
    result = data[columns].agg(["count", "mean", "median", "min", "max", "std", "sum"]).T
    return {"statistics": records(result.rename_axis("column").reset_index())}


def aggregate_data(data: pd.DataFrame, group_by: list[str], column: str,
                   operation: str, ascending: bool = False, limit: int = 100,
                   conditions: list[dict] | None = None) -> dict:
    """Group rows and aggregate one selected measure."""
    check_columns(data, group_by)
    if operation not in OPERATIONS:
        raise ValueError("Неизвестная операция агрегации.")
    check_columns(data, [column], numeric=operation in ["sum", "mean", "median"])
    check_limit(limit)
    if type(ascending) is not bool:
        raise ValueError("ascending должен быть логическим значением.")
    if "value" in group_by:
        raise ValueError("Имя группировки value зарезервировано для результата.")
    source = data if conditions is None else apply_conditions(data, conditions)
    result = source.groupby(group_by, dropna=False)[column].agg(operation).reset_index(name="value")
    result = result.sort_values("value", ascending=ascending)
    return {"operation": operation, "column": column, "total_groups": len(result),
            "matched_rows": len(source), "returned_groups": min(len(result), limit),
            "truncated": len(result) > limit, "rows": records(result.head(limit))}


def apply_conditions(data: pd.DataFrame, conditions: list[dict]) -> pd.DataFrame:
    """Select all matching rows before any output limit is applied."""
    if not isinstance(conditions, list) or not conditions:
        raise ValueError("Укажите хотя бы одно условие.")
    result = data
    for condition in conditions:
        if not isinstance(condition, dict) or set(condition) != {"column", "operator", "value"}:
            raise ValueError("Условие должно содержать column, operator и value.")
        column, operator, value = condition["column"], condition["operator"], condition["value"]
        check_columns(data, [column])
        if operator not in COMPARISONS:
            raise ValueError("Неизвестный оператор сравнения.")
        series = result[column]
        if pd.api.types.is_bool_dtype(series):
            valid = type(value) is bool
        elif pd.api.types.is_numeric_dtype(series):
            valid = type(value) in (int, float) and math.isfinite(value)
        else:
            valid = isinstance(value, str)
        if not valid:
            raise ValueError(f"Несовместимый тип значения для столбца «{column}».")
        result = result[getattr(series, operator)(value).fillna(False)]
    return result


def filter_data(data: pd.DataFrame, conditions: list[dict], limit: int = 20) -> dict:
    """Return a bounded preview and the exact count of all matching rows."""
    check_limit(limit)
    result = apply_conditions(data, conditions)
    return {"matched_rows": len(result), "returned_rows": min(len(result), limit),
            "truncated": len(result) > limit, "rows": records(result.head(limit))}


def get_unique_values(data: pd.DataFrame, column: str, limit: int = 100) -> dict:
    """Return distinct values with an explicit result limit."""
    check_columns(data, [column])
    check_limit(limit)
    unique = data[[column]].drop_duplicates()
    return {"column": column, "total_unique": len(unique),
            "returned_values": min(len(unique), limit), "truncated": len(unique) > limit,
            "values": [row[column] for row in records(unique.head(limit))]}


FUNCTIONS = {
    "get_dataset_info": get_dataset_info,
    "get_summary_statistics": get_summary_statistics,
    "aggregate_data": aggregate_data,
    "filter_data": filter_data,
    "get_unique_values": get_unique_values,
}


def execute_tool(data: pd.DataFrame, name: str, arguments: Any) -> dict:
    """Dispatch only registered tools and return structured success or error."""
    try:
        if name not in FUNCTIONS:
            raise ValueError("Инструмент недоступен.")
        if not isinstance(arguments, dict):
            raise ValueError("Аргументы должны быть JSON-объектом.")
        result = FUNCTIONS[name](data, **arguments)
        return {"status": "ok", "result": json.loads(json.dumps(result, allow_nan=False, ensure_ascii=False))}
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        return {"status": "error", "error": str(error)}
    except Exception:
        return {"status": "error", "error": "Не удалось выполнить вычисление."}


def schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties,
                       "required": required, "additionalProperties": False},
    }}


COLUMN = {"type": "string"}
COLUMNS = {"type": "array", "items": COLUMN, "minItems": 1}
LIMIT = {"type": "integer", "minimum": 1, "maximum": 100}
CONDITIONS = {"type": "array", "minItems": 1, "items": {
    "type": "object", "properties": {"column": COLUMN,
        "operator": {"type": "string", "enum": COMPARISONS},
        "value": {"type": ["string", "number", "boolean"]}},
    "required": ["column", "operator", "value"], "additionalProperties": False,
}}
TOOL_SCHEMAS = [
    schema("get_dataset_info", "Размер, столбцы, типы и пропуски.", {}, []),
    schema("get_summary_statistics", "Описательная статистика числовых столбцов.",
           {"columns": COLUMNS}, ["columns"]),
    schema("aggregate_data", "Точная агрегация по всем строкам, подходящим под conditions (или всему датасету). count считает непустые значения; limit ограничивает только выдачу групп. value — итоговая метрика.",
           {"group_by": COLUMNS, "column": COLUMN, "operation": {"type": "string", "enum": OPERATIONS},
            "ascending": {"type": "boolean", "default": False}, "limit": LIMIT, "conditions": CONDITIONS},
           ["group_by", "column", "operation"]),
    schema("filter_data", "Фильтрация AND; matched_rows — точное число совпадений, rows — предпросмотр до limit, truncated сообщает об усечении. Даты CSV сравниваются как строки.",
           {"conditions": CONDITIONS, "limit": LIMIT}, ["conditions"]),
    schema("get_unique_values", "Уникальные значения столбца; total_unique — полное количество, values — ограниченный список.", {"column": COLUMN, "limit": LIMIT}, ["column"]),
]
