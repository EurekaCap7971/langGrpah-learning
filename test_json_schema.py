from fastmcp.utilities.json_schema_type import json_schema_to_type
from pydantic import BaseModel
from typing import get_type_hints

schema = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "age": {"type": "integer"},
        "is_active": {"type": "boolean"}
    },
    "required": ["name"]
}

Model = json_schema_to_type(schema, name="TestModel")
print(f"Type: {type(Model)}")
print(f"Bases: {Model.__bases__}")
try:
    print(f"Is subclass of BaseModel: {issubclass(Model, BaseModel)}")
except TypeError:
    print("Not a class")

# 检查是否是 dataclass
from dataclasses import is_dataclass
print(f"Is dataclass: {is_dataclass(Model)}")
