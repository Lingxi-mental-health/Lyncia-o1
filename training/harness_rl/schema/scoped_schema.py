"""Closed keyed outputs bind each result to its own scope before decoding."""

from functools import lru_cache
import json


def object_schema(properties):
    return dict(
        type="object", properties=properties, required=list(properties), additionalProperties=False
    )


def keyed_schema(field, schemas):
    return object_schema({field: object_schema({str(k): v for k, v in schemas.items()})})


def unpack(payload, field, identifiers, id_field):
    """Normalize closed keyed wire output to the existing validator's list.

    Arrays are retained for archived outputs/injected callers; existing strict
    validators still check identity, cardinality and scope in both cases.
    """
    values = payload.get(field) if isinstance(payload, dict) else None
    if isinstance(values, dict):
        if set(values) != {str(k) for k in identifiers}:
            raise ValueError(f"{field}: missing/extra result keys")
        result = []
        for identifier in identifiers:
            item = values[str(identifier)]
            if not isinstance(item, dict):
                raise ValueError(f"{field}: result must be an object")
            if id_field in item and item[id_field] != identifier:
                raise ValueError(f"{field}: key/identity mismatch")
            result.append({**item, id_field: identifier})
        payload = {**payload, field: result}
    return payload


def nonblank(max_length):
    # This deployed XGrammar cannot compile negated non-ASCII classes.
    # A Chinese/ASCII-alphanumeric first character is unambiguously nonblank;
    # the bounded remainder permits Unicode but excludes raw JSON delimiters.
    return dict(
        type="string",
        minLength=1,
        maxLength=max_length,
        pattern=r'^[A-Za-z0-9一-鿿][^\x00-\x1F"\\]{0,' + str(max_length - 1) + "}$",
    )


def flag_schema(keys, *, require_any=False):
    """Unique selections without relying on unsupported array uniqueItems."""
    keys = list(keys)
    if not require_any:
        return object_schema({key: dict(type="boolean") for key in keys})
    # Disjoint branches: first selected key is fixed true, preceding keys false.
    return dict(
        anyOf=[
            object_schema(
                {
                    key: (
                        dict(type="boolean", enum=[False])
                        if n < i
                        else dict(type="boolean", enum=[True])
                        if n == i
                        else dict(type="boolean")
                    )
                    for n, key in enumerate(keys)
                }
            )
            for i in range(len(keys))
        ]
    )


def unpack_flags(value, keys):
    if not isinstance(value, dict):
        return value
    if set(value) != set(keys) or any(type(v) is not bool for v in value.values()):
        raise ValueError("invalid selection flags")
    return [key for key in keys if value[key]]


def share_subschemas(schema):
    """Hoist repeated schemas into $defs without changing property order.

    Bounded string regexes expand to hundreds of grammar rules. Repeating the
    same inline regex in every branch/turn makes cold token-mask compilation
    expensive; a shared $ref emits it once. This is a transport-only rewrite.
    """
    from collections import Counter

    counts = Counter()

    def key(node):
        return json.dumps(node, ensure_ascii=False, separators=(",", ":"))

    def eligible(node):
        return (
            isinstance(node, dict)
            and any(k in node for k in ("type", "anyOf", "oneOf"))
            and len(key(node)) >= 80
        )

    def count(node):
        if eligible(node):
            counts[key(node)] += 1
        if isinstance(node, dict):
            for value in node.values():
                count(value)
        elif isinstance(node, list):
            for value in node:
                count(value)

    count(schema)
    definitions = dict(schema.get("$defs", {}))
    names = {}

    def rewrite(node, root=False):
        if isinstance(node, list):
            return [rewrite(x) for x in node]
        if not isinstance(node, dict):
            return node
        ident = key(node)
        if not root and eligible(node) and counts[ident] > 1:
            if ident not in names:
                name = "r16_shared_" + str(len(names))
                while name in definitions:
                    name += "_"
                names[ident] = name
                definitions[name] = {k: rewrite(v) for k, v in node.items()}
            return {"$ref": "#/$defs/" + names[ident]}
        return {k: (v if k == "$defs" else rewrite(v)) for k, v in node.items()}

    out = rewrite(schema, root=True)
    if definitions:
        out["$defs"] = definitions
    return out


@lru_cache(maxsize=32)
def compact_grammar(schema_json):
    """Compile schema to JSON grammar without arbitrary formatting whitespace.

    Using per-request EBNF also works against existing SGLang services, so a
    replay checks the very same constraint used by the restarted rollout.
    """
    from xgrammar import Grammar

    return str(
        Grammar.from_json_schema(
            share_subschemas(json.loads(schema_json)), any_whitespace=False, separators=(",", ":")
        )
    )


def grammar_for(response_format):
    return compact_grammar(json.dumps(response_format["json_schema"]["schema"], ensure_ascii=False))
