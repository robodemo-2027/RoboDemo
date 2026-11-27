"""Assert the already-strict label schema before dispatch; never relax semantics."""

import copy

WIRE_SCHEMA_VERSION = "refreward-strict-wire-v1"


def strict_wire_schema(model):
    schema = copy.deepcopy(model.model_json_schema())

    def visit(node):
        if isinstance(node, list):
            for value in node:
                visit(value)
        elif isinstance(node, dict):
            if "default" in node:
                raise ValueError("strict wire schema must not contain defaults")
            if node.get("type") == "object" or "properties" in node:
                properties = node.get("properties", {})
                if (node.get("additionalProperties") is not False
                        or set(node.get("required", [])) != set(properties)):
                    raise ValueError("strict wire objects require every property and additionalProperties=false")
            for value in node.values():
                visit(value)
    visit(schema)
    if schema.get("type") != "object" or "anyOf" in schema:
        raise ValueError("structured output root must be an object")
    return schema
