#!/usr/bin/env python3
"""
Work out what changed between two versions of an OpenAPI spec and describe it
as a git commit message.

The two specs are compared as parsed JSON, not as text, so moving something
around in the file is never reported as a change. Endpoints are matched by
method + path, schemas and fields by name, and every line of the message comes
from that comparison rather than from a language model.

Standard library only. Try it on any commit:

    python openapi_diff.py HEAD~1 HEAD
    python openapi_diff.py 4b486dc~1 4b486dc
"""

import copy
import difflib
import json
import re
import subprocess
import sys
from collections import Counter, OrderedDict, namedtuple

METHODS = ('get', 'post', 'put', 'patch', 'delete', 'head', 'options', 'trace')

SUBJECT_MAX = 72      # git convention
LIST_MAX = 100        # entries listed per section before "... and N more"
TEXT_MAX = 240        # characters quoted from a description
TEXT_EDITS = 3        # edits listed per description

# op:   '+' added, '-' removed, '~' changed
# kind: 'api' (behaviour), 'docs' (wording only), 'example', or 'title' (generated
#       labels, only shown when nothing else changed)
Change = namedtuple('Change', 'op where detail kind')


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def _canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


def _short(value, limit=60):
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    text = re.sub(r'\s+', ' ', text).strip()
    return text if len(text) <= limit else text[:limit - 3].rstrip() + '...'


def _same(a, b):
    """Equality that tells 0 from false and 1 from true, unlike ==."""
    return a == b and _canon(a) == _canon(b)


def _arrow(old, new, limit=60):
    """'old -> new', or 'updated' if the difference is past the cut-off."""
    a, b = _short(old, limit), _short(new, limit)
    if a == b and a.endswith('...'):
        return 'updated'
    if a == b:
        a, b = _canon(old), _canon(new)  # e.g. 5 -> "5"
    return f'{a} -> {b}'


def _plural(count, noun):
    return f"{count} {noun}" + ('' if count == 1 else 's')


def _ref_name(ref):
    return ref.rsplit('/', 1)[-1]


def _leaves(node, path=()):
    """Every scalar in a JSON tree with its position, ignoring titles."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key != 'title' or isinstance(value, dict):
                yield from _leaves(value, path + (key,))
    elif isinstance(node, list):
        for value in node:
            yield from _leaves(value, path + ('[]',))
    else:
        yield (path, _canon(node))


def _similarity(old, new):
    a, b = Counter(_leaves(old)), Counter(_leaves(new))
    total = sum(a.values()) + sum(b.values())
    return 2 * sum((a & b).values()) / total if total else 0.0


def _refs(node):
    """Names of all component schemas referenced anywhere inside node."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == '$ref' and isinstance(value, str):
                yield _ref_name(value)
            else:
                yield from _refs(value)
    elif isinstance(node, list):
        for value in node:
            yield from _refs(value)


def _ref_places(node, path=()):
    """(position, schema name) for every reference to a component schema."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == '$ref' and isinstance(value, str):
                yield path, _ref_name(value)
            else:
                yield from _ref_places(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _ref_places(value, path + (index,))


# --------------------------------------------------------------------------
# Describing a change in prose (description, summary, ...)
# --------------------------------------------------------------------------

def _sentences(text):
    """Sentences, bullets and paragraphs of a description, without HTML tags."""
    text = HTML_TAG.sub('', str(text or ''))
    pieces = []
    for block in re.split(r'\n\s*\n|\n(?=\s*[-*#])', text):
        block = ' '.join(block.split())
        pieces += [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z`"\[(])', block) if s]
    return pieces


CODE_BLOCK = re.compile(r'```.*?(```|\Z)', re.S)


def _bare(text):
    """Text without case, spacing and sentence punctuation, but with signs and decimals."""
    return re.sub(r'[\s,;:`\'"()*]|\.(?!\d)', '', text).lower()


# Only real markup: "<user_id>" in a description is a placeholder, not a tag
HTML_TAG = re.compile(r'</?(?:a|b|br|code|div|em|h\d|hr|i|li|ol|p|pre|span|strong|table|tbody|td|th|thead|tr|u|ul)\b[^>]*>', re.I)


def _sentence_change(old, new):
    """Describe an edit inside one sentence, or None if only punctuation moved."""
    if _bare(old) == _bare(new):
        return None
    if len(old) <= TEXT_MAX // 2 and len(new) <= TEXT_MAX // 2:
        return f'"{old}" -> "{new}"'

    # Too long to quote in full: quote the words that differ, with some context
    a, b = old.split(), new.split()
    parts = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        gone, came = (' '.join(t).rstrip(',;') for t in (a[i1:i2], b[j1:j2]))
        if tag == 'equal' or _bare(gone) == _bare(came):
            continue
        if tag == 'insert':
            parts.append(f'added "{_short(came, TEXT_MAX)}"')
        elif tag == 'delete':
            parts.append(f'removed "{_short(gone, TEXT_MAX)}"')
        else:
            before, after = max(0, i1 - 3), i2 + 3
            parts.append('"{}" -> "{}"'.format(
                _short(' '.join(a[before:after]), TEXT_MAX // 2),
                _short(' '.join(b[j1 - (i1 - before):j2 + 3]), TEXT_MAX // 2)))
    if len(parts) > 2:
        return f'reworded: "{_short(new, TEXT_MAX)}"'
    return '; '.join(parts)


def _text_changes(old, new, label):
    """Describe what is different between two pieces of text, one edit per item."""
    code_changed = [m.group() for m in CODE_BLOCK.finditer(str(old))] \
        != [m.group() for m in CODE_BLOCK.finditer(str(new))]
    a, b = (_sentences(CODE_BLOCK.sub('', str(text or ''))) for text in (old, new))
    if a == b:
        return [f"{label} {'code sample updated' if code_changed else 'formatting'}"]
    if not a:
        return [f'{label} added: "{_short(" ".join(b), TEXT_MAX)}"']
    if not b:
        return [f'{label} removed (was "{_short(" ".join(a), TEXT_MAX // 2)}")']

    # Pair up the sentences that were edited; the rest were added or removed
    gone, came = [s for s in a if s not in b], [s for s in b if s not in a]
    scored = [(difflib.SequenceMatcher(None, x.split(), y.split(), autojunk=False).ratio(), i, j)
              for i, x in enumerate(gone) for j, y in enumerate(came)]
    pairs = {}
    for ratio, i, j in sorted(scored, reverse=True):
        if ratio >= 0.5 and i not in pairs and j not in pairs.values():
            pairs[i] = j
    if len(gone) == len(a) and not pairs:
        return [f'{label} rewritten: "{_short(" ".join(b), TEXT_MAX)}"']

    edits = [_sentence_change(gone[i], came[j]) for i, j in sorted(pairs.items())]
    edits = [f'{label} {edit}' for edit in edits if edit]
    added = [s for j, s in enumerate(came) if j not in pairs.values()]
    removed = [s for i, s in enumerate(gone) if i not in pairs]
    if added:
        edits.insert(0, f'{label} now also says "{_short(" ".join(added), TEXT_MAX)}"')
    if removed:
        edits.append(f'{label} no longer says "{_short(" ".join(removed), TEXT_MAX // 2)}"')
    if not edits:
        a, b = ' '.join(a), ' '.join(b)
        if max(len(a), len(b)) <= TEXT_MAX // 2:
            return [f'{label} "{a}" -> "{b}"']
        return [f'{label}: only capitals, punctuation or order']
    if len(edits) > TEXT_EDITS:
        edits = edits[:TEXT_EDITS] + [f'{label}: {_plural(len(edits) - TEXT_EDITS, "smaller edit")} not shown']
    return edits


# --------------------------------------------------------------------------
# Comparing schemas
# --------------------------------------------------------------------------

def _unwrap(schema):
    """Treat {"allOf": [X], ...} as X plus the surrounding keywords."""
    if isinstance(schema, dict) and isinstance(schema.get('allOf'), list) \
            and len(schema['allOf']) == 1 and isinstance(schema['allOf'][0], dict):
        merged = {k: v for k, v in schema.items() if k != 'allOf'}
        for key, value in schema['allOf'][0].items():
            merged.setdefault(key, value)
        return merged
    return schema


def _type(schema):
    """Short readable type, e.g. 'string (date-time)' or 'array of DoorV2'."""
    schema = _unwrap(schema)
    if not isinstance(schema, dict):
        return 'any'
    if isinstance(schema.get('$ref'), str):
        return _ref_name(schema['$ref'])
    for key, joiner in (('oneOf', ' | '), ('anyOf', ' | '), ('allOf', ' & ')):
        if key in schema:
            return joiner.join(sorted(_type(s) for s in schema[key] or [])) or 'any'
    kind = schema.get('type', 'object' if 'properties' in schema else 'any')
    if isinstance(kind, list):
        kind = ' | '.join(map(str, kind))
    if kind == 'array':
        return f"array of {_type(schema.get('items', {}))}"
    return f"{kind} ({schema['format']})" if 'format' in schema else kind


def _field_note(schema, required):
    note = f"{_type(schema)}, {'required' if required else 'optional'}"
    schema = _unwrap(schema)
    if isinstance(schema, dict):
        if schema.get('default') is not None:
            note += f", default {_short(schema['default'], 30)}"
        if schema.get('enum'):
            note += f", one of {_short(', '.join(map(str, schema['enum'])), 70)}"
    return note


TYPE_KEYS = {'type', 'format', '$ref', 'allOf', 'anyOf', 'oneOf', 'items', 'properties',
             'required', 'enum', 'additionalProperties'}
DOC_KEYS = {'description', 'title', 'summary', 'externalDocs'}
EXAMPLE_KEYS = {'example', 'examples'}
LIMIT_KEYS = {'minimum', 'maximum', 'exclusiveMinimum', 'exclusiveMaximum'}


def _limit(schema, bound, exclusive, words):
    """'at least 0', 'more than 0' or 'none', for OpenAPI 3.0 and 3.1 styles."""
    strict = schema.get(exclusive)
    if isinstance(strict, (int, float)) and not isinstance(strict, bool):
        return f'{words[1]} {strict}'
    if schema.get(bound) is None:
        return 'none'
    return f'{words[1] if strict else words[0]} {schema[bound]}'


def _diff_enum(old, new, where):
    known, wanted = {_canon(v) for v in old}, {_canon(v) for v in new}
    added = [v for v in new if _canon(v) not in known]
    removed = [v for v in old if _canon(v) not in wanted]
    if added:
        yield Change('+', where, f"allowed value{'s' * (len(added) > 1)} {', '.join(map(str, added))}", 'api')
    if removed:
        yield Change('-', where, f"allowed value{'s' * (len(removed) > 1)} {', '.join(map(str, removed))}", 'api')


def _pair_renamed(removed, added, old_items, new_items):
    """Spot fields that only changed style, e.g. byte_range -> byteRange."""
    def plain(name):
        return re.sub(r'(?<=\w)[_\-\s](?=\w)', '', str(name)).replace('_', '').lower()

    pairs = {}
    for name in removed:
        for other in added:
            if other not in pairs.values() and plain(name) == plain(other) \
                    and _type(old_items[name]) == _type(new_items[other]):
                pairs[name] = other
                break
    return pairs


def _diff_schema(old, new, where=''):
    """Yield Changes between two schemas. `where` is a dotted field path."""
    if _unordered(old) == _unordered(new):
        return
    before, after = _unordered(old), _unordered(new)
    old, new = _unwrap(old), _unwrap(new)
    if not isinstance(old, dict) or not isinstance(new, dict):
        yield Change('~', where, _arrow(old, new), 'api')
        return

    found = False
    old_type, new_type = _type(old), _type(new)
    both_lists = isinstance(old.get('items'), dict) and isinstance(new.get('items'), dict)
    if old_type != new_type and not both_lists:  # for lists, reported on "field[]" below
        found = True
        yield Change('~', where, f'type {_arrow(old_type, new_type, 90)}', 'api')

    def join(name):
        return f'{where}.{name}' if where else name

    # Fields
    old_props, new_props = (s['properties'] if isinstance(s.get('properties'), dict) else {}
                            for s in (old, new))
    old_req, new_req = (set(s['required']) if isinstance(s.get('required'), list) else set()
                        for s in (old, new))
    removed = [n for n in old_props if n not in new_props]
    added = [n for n in new_props if n not in old_props]
    renamed = _pair_renamed(removed, added, old_props, new_props)
    for name in added:
        if name not in renamed.values():
            found = True
            yield Change('+', join(name), _field_note(new_props[name], name in new_req), 'api')
    for name in removed:
        if name not in renamed:
            found = True
            yield Change('-', join(name), '', 'api')
    for name, other in renamed.items():
        found = True
        yield Change('~', join(name), f'renamed to {other}', 'api')
    for name in old_props:
        other = renamed.get(name, name)
        if other in new_props:
            if (name in old_req) != (other in new_req):
                found = True
                yield Change('~', join(other),
                             'now required' if other in new_req else 'now optional', 'api')
            for change in _diff_schema(old_props[name], new_props[other], join(other)):
                found = True
                yield change
    # "required" entries that have no matching field in this schema
    for name in sorted((old_req ^ new_req) - set(old_props) - set(new_props)):
        found = True
        yield Change('~', join(name),
                     'now required' if name in new_req else 'now optional', 'api')

    if not _same(old.get('enum'), new.get('enum')):
        for change in _diff_enum(old.get('enum') or [], new.get('enum') or [], where):
            found = True
            yield change

    if both_lists:
        for change in _diff_schema(old['items'], new['items'], where + '[]'):
            found = True
            yield change

    a, b = old.get('additionalProperties'), new.get('additionalProperties')
    if not _same(a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for change in _diff_schema(a, b, join('*')):
                found = True
                yield change
        else:
            def says(value):
                if value is False:
                    return 'not allowed'
                if not isinstance(value, dict) or not value:
                    return 'anything'
                return _short(_field_note(value, True).replace(', required', ''), 90)
            if says(a) != says(b):
                found = True
                yield Change('~', where, f'other keys {says(a)} -> {says(b)}', 'api')

    # Variants: compare the inline ones pairwise; references show up in the type
    for key in ('allOf', 'anyOf', 'oneOf'):
        a = [s for s in old.get(key) or [] if isinstance(s, dict) and '$ref' not in s]
        b = [s for s in new.get(key) or [] if isinstance(s, dict) and '$ref' not in s]
        for left, right in zip([s for s in a if s not in b], [s for s in b if s not in a]):
            for change in _diff_schema(left, right, where):
                found = True
                yield change

    for label, bound, exclusive, words in (
            ('lower limit', 'minimum', 'exclusiveMinimum', ('at least', 'more than')),
            ('upper limit', 'maximum', 'exclusiveMaximum', ('at most', 'less than'))):
        a, b = (_limit(s, bound, exclusive, words) for s in (old, new))
        if a != b:
            found = True
            yield Change('~', where, f'{label} {a} -> {b}', 'api')

    # Everything else: defaults, lengths, wording, examples, unknown keywords
    for key in sorted((old.keys() | new.keys()) - TYPE_KEYS - LIMIT_KEYS):
        a, b = old.get(key), new.get(key)
        if _same(a, b) and (key in old) == (key in new):
            continue
        found = True
        if key in EXAMPLE_KEYS:
            yield Change('~', where, 'example updated', 'example')
        elif key in DOC_KEYS:
            for text in _text_changes(a, b, key):
                yield Change('~', where, text, 'title' if key == 'title' else 'docs')
        elif key not in old:
            yield Change('~', where, f'{key} {_short(b)} added', 'api')
        elif key not in new:
            yield Change('~', where, f'{key} {_short(a)} removed', 'api')
        else:
            yield Change('~', where, f'{key} {_arrow(a, b)}', 'api')

    # Never drop a difference silently, however unusual (order alone is not one)
    if not found and before != after:
        yield Change('~', where, 'definition changed', 'api')


def _unordered(node):
    """Canonical text in which the order of keys and list entries does not matter."""
    if isinstance(node, dict):
        return '{' + ','.join(f'{json.dumps(k)}:{_unordered(node[k])}' for k in sorted(node)) + '}'
    if isinstance(node, list):
        return '[' + ','.join(sorted(map(_unordered, node))) + ']'
    return json.dumps(node, ensure_ascii=False)


# --------------------------------------------------------------------------
# Comparing endpoints
# --------------------------------------------------------------------------

def _param_key(param):
    if not isinstance(param, dict):
        return '?', _short(param)
    return str(param.get('in', '?')), str(param.get('name') or _ref_name(str(param.get('$ref', '?'))))


def _operations(spec):
    """{(METHOD, path): operation}, with path-level parameters merged in."""
    result = OrderedDict()
    for path, item in (spec.get('paths') or {}).items():
        if not isinstance(item, dict):
            continue
        for method in METHODS:
            if isinstance(item.get(method), dict):
                operation = dict(item[method])
                own = operation.get('parameters')
                own = own if isinstance(own, list) else []
                names = {_param_key(p) for p in own}
                shared = [p for p in item.get('parameters') or [] if _param_key(p) not in names]
                if own or shared:
                    operation['parameters'] = own + shared
                result[(method.upper(), path)] = operation
    return result


def _diff_content(old, new, label):
    """Compare the media types of a request body or response."""
    old, new = old or {}, new or {}
    for media in sorted(old.keys() | new.keys()):
        name = label if len(old.keys() | new.keys()) == 1 else f'{label} ({media})'
        if media not in old:
            yield Change('~', name, f"now returns {_type(new[media].get('schema', {}))}"
                         if label.startswith('response') else f"now accepts {_type(new[media].get('schema', {}))}", 'api')
        elif media not in new:
            yield Change('~', name, f"no longer has a body (was {_type(old[media].get('schema', {}))})", 'api')
        else:
            yield from _prefix(name, _diff_schema(old[media].get('schema', {}),
                                                  new[media].get('schema', {})))
            rest = [k for k in old[media].keys() | new[media].keys()
                    if k != 'schema' and old[media].get(k) != new[media].get(k)]
            for key in sorted(rest):
                kind = 'example' if key in EXAMPLE_KEYS else 'api'
                yield Change('~', name, f'{key} updated', kind)


def _diff_extra(old, new, known, label):
    """Keys of a response or request body that have no handling of their own."""
    for key in sorted((old.keys() | new.keys()) - known):
        if key not in old:
            yield Change('~', label, f'{key} added: {_short(new[key])}', 'api')
        elif key not in new:
            yield Change('~', label, f'{key} removed', 'api')
        elif _unordered(old[key]) != _unordered(new[key]):
            yield Change('~', label, f'{key} {_arrow(old[key], new[key])}', 'api')


def _prefix(label, changes):
    for change in changes:
        yield change._replace(where=f'{label} {change.where}'.strip())


def _diff_operation(old, new):
    if old == new:
        return

    # Parameters, matched by location + name
    def by_key(operation):
        return OrderedDict((_param_key(p), p if isinstance(p, dict) else {})
                           for p in operation.get('parameters') or [])
    a, b = by_key(old), by_key(new)
    removed, added = [k for k in a if k not in b], [k for k in b if k not in a]
    renamed = {}
    for place in sorted({k[0] for k in removed}):
        pairs = _pair_renamed([n for p, n in removed if p == place],
                              [n for p, n in added if p == place],
                              {n: a[(p, n)].get('schema', {}) for p, n in removed if p == place},
                              {n: b[(p, n)].get('schema', {}) for p, n in added if p == place})
        renamed.update({(place, x): (place, y) for x, y in pairs.items()})
    for key in added:
        if key not in renamed.values():
            yield Change('+', f'{key[0]} param {key[1]}',
                         _field_note(b[key].get('schema', {}), b[key].get('required')), 'api')
    for key in removed:
        if key not in renamed:
            yield Change('-', f'{key[0]} param {key[1]}', '', 'api')
    for key, param in a.items():
        other = renamed.get(key, key)
        if other not in b:
            continue
        label = f'{other[0]} param {other[1]}'
        if other != key:
            yield Change('~', f'{key[0]} param {key[1]}', f'renamed to {other[1]}', 'api')
        if bool(param.get('required')) != bool(b[other].get('required')):
            yield Change('~', label,
                         'now required' if b[other].get('required') else 'now optional', 'api')
        yield from _prefix(label, _diff_schema(param.get('schema', {}), b[other].get('schema', {})))
        for field in sorted(param.keys() | b[other].keys()):
            if field in ('in', 'name', 'required', 'schema') or param.get(field) == b[other].get(field):
                continue
            if field in DOC_KEYS:
                for text in _text_changes(param.get(field), b[other].get(field), field):
                    yield Change('~', label, text, 'docs')
            elif field in EXAMPLE_KEYS:
                yield Change('~', label, 'example updated', 'example')
            else:
                yield Change('~', label, f'{field} {_arrow(param.get(field), b[other].get(field))}', 'api')

    # Request body
    a, b = old.get('requestBody'), new.get('requestBody')
    if a != b:
        if a is None:
            kinds = {_type(c.get('schema', {})) for c in (b.get('content') or {}).values()}
            yield Change('+', 'request body', ', '.join(sorted(kinds)), 'api')
        elif b is None:
            yield Change('-', 'request body', '', 'api')
        else:
            if bool(a.get('required')) != bool(b.get('required')):
                yield Change('~', 'request body',
                             'now required' if b.get('required') else 'now optional', 'api')
            if a.get('description') != b.get('description'):
                for text in _text_changes(a.get('description'), b.get('description'), 'description'):
                    yield Change('~', 'request body', text, 'docs')
            yield from _diff_content(a.get('content'), b.get('content'), 'request body')
            yield from _diff_extra(a, b, {'required', 'description', 'content'}, 'request body')

    # Responses
    a, b = old.get('responses') or {}, new.get('responses') or {}
    for code in b:
        if code not in a:
            kinds = {_type(c.get('schema', {})) for c in (b[code].get('content') or {}).values()}
            note = _short(b[code].get('description', ''), 50)
            yield Change('+', f'response {code}', ' '.join(
                filter(None, [note, f"({', '.join(sorted(kinds))})" if kinds else ''])), 'api')
    for code in a:
        if code not in b:
            yield Change('-', f'response {code}', _short(a[code].get('description', ''), 50), 'api')
        elif a[code] != b[code]:
            label = f'response {code}'
            yield from _diff_content(a[code].get('content'), b[code].get('content'), label)
            heads_a, heads_b = a[code].get('headers') or {}, b[code].get('headers') or {}
            for name in heads_b:
                if name not in heads_a:
                    yield Change('+', f'{label} header {name}', '', 'api')
            for name in heads_a:
                if name not in heads_b:
                    yield Change('-', f'{label} header {name}', '', 'api')
                elif _unordered(heads_a[name]) != _unordered(heads_b[name]):
                    yield Change('~', f'{label} header {name}', 'definition changed', 'api')
            yield from _diff_extra(a[code], b[code], {'content', 'headers', 'description'}, label)
            if a[code].get('description') != b[code].get('description'):
                for text in _text_changes(a[code].get('description'), b[code].get('description'), 'description'):
                    yield Change('~', label, text, 'docs')

    # Everything else on the operation
    done = {'parameters', 'requestBody', 'responses'}
    for key in sorted((old.keys() | new.keys()) - done):
        a, b = old.get(key), new.get(key)
        if a == b:
            continue
        if key in DOC_KEYS:
            for text in _text_changes(a, b, key):
                yield Change('~', '', text, 'docs')
        elif key == 'deprecated':
            yield Change('~', '', 'now deprecated' if b else 'no longer deprecated', 'api')
        elif key == 'security':
            def says(value):
                if value is None:
                    return 'default'
                return ' or '.join(' + '.join(
                    name + (f"[{', '.join(scopes)}]" if scopes else '') for name, scopes in s.items())
                    or 'no login' for s in value) or 'none'
            if _unordered(a) != _unordered(b):
                yield Change('~', '', f'auth {_arrow(says(a), says(b), 90)}', 'api')
        elif key == 'tags' and sorted(map(str, a or [])) == sorted(map(str, b or [])):
            continue
        elif key == 'tags':
            yield Change('~', '', f"tag {', '.join(map(str, a or [])) or 'none'} -> "
                                  f"{', '.join(map(str, b or [])) or 'none'}", 'docs')
        else:
            yield Change('~', '', f'{key} {_arrow(a, b)}', 'api')


def _compare(function, old, new):
    """
    Run one comparison so that nothing is lost: a difference that produced no
    line, or a malformed definition that could not be read, is still reported.
    """
    if _unordered(old) == _unordered(new):
        return []
    try:
        changes = _unique(function(old, new))
    except Exception:
        changes = []
    return changes or [Change('~', '', 'definition changed (see the diff)', 'api')]


# --------------------------------------------------------------------------
# Comparing whole specs
# --------------------------------------------------------------------------

class SpecDiff:
    """What changed between two specs, grouped by endpoint and schema."""

    def __init__(self, old, new):
        old, new = copy.deepcopy(old), copy.deepcopy(new)
        old_schemas = (old.get('components') or {}).get('schemas') or {}
        new_schemas = (new.get('components') or {}).get('schemas') or {}

        # Schemas first, because a rename there alters every $ref to it
        removed = [n for n in old_schemas if n not in new_schemas]
        added = [n for n in new_schemas if n not in old_schemas]
        self.schemas_renamed = self._match_schemas(old, new, old_schemas, new_schemas, removed, added)
        self.schemas_added = [n for n in added if n not in self.schemas_renamed.values()]
        self.schemas_removed = [n for n in removed if n not in self.schemas_renamed]
        if self.schemas_renamed:
            self._rename_refs(old, self.schemas_renamed)

        self.schemas_changed = OrderedDict()
        for name in old_schemas:
            other = self.schemas_renamed.get(name, name)
            if other in new_schemas:
                changes = _compare(_diff_schema, old_schemas[name], new_schemas[other])
                if name in self.schemas_renamed:
                    changes = [c for c in changes if c.kind != 'title']
                if changes:
                    self.schemas_changed[other] = changes

        # Endpoints
        old_ops, new_ops = _operations(old), _operations(new)
        removed = [k for k in old_ops if k not in new_ops]
        added = [k for k in new_ops if k not in old_ops]
        self.endpoints_renamed = self._match_endpoints(removed, added, old_ops, new_ops)
        self.endpoints_added = [k for k in added if k not in self.endpoints_renamed.values()]
        self.endpoints_removed = [k for k in removed if k not in self.endpoints_renamed]
        self.endpoints_changed = OrderedDict()
        for key in old_ops:
            other = self.endpoints_renamed.get(key, key)
            if other in new_ops:
                changes = _compare(_diff_operation, old_ops[key], new_ops[other])
                if changes:
                    self.endpoints_changed[other] = changes

        self.summaries = {k: op.get('summary') for k, op in list(old_ops.items()) + list(new_ops.items())}
        self.other = self._diff_rest(old, new)
        self._usage = self._schema_usage(new, new_ops)
        self._new_schemas = new_schemas
        self.request_schemas = set(self._schema_usage(new, {
            key: {k: op.get(k) for k in ('parameters', 'requestBody')} for key, op in new_ops.items()}))

    # -- matching ----------------------------------------------------------

    # A pair that is missed here is reported as one removed and one added, which
    # is still true, so only clear cases are called a rename.

    @staticmethod
    def _match_schemas(old, new, old_schemas, new_schemas, removed, added):
        """Same content, and either used in the same places or nearly the same name."""
        swaps = set()
        if removed and added:
            before, after = dict(_ref_places(old)), dict(_ref_places(new))
            swaps = {(name, after[place]) for place, name in before.items() if place in after}
        scored = []
        for name in removed:
            for other in added:
                alike = difflib.SequenceMatcher(None, name, other).ratio()
                if (name, other) in swaps or alike >= 0.85:
                    score = _similarity(old_schemas[name], new_schemas[other])
                    if score >= 0.9:
                        scored.append((score, alike, name, other))
        return _best_pairs(scored)

    @staticmethod
    def _match_endpoints(removed, added, old_ops, new_ops):
        """Same method and operationId, and mostly the same definition."""
        scored = []
        for key in removed:
            for other in added:
                a, b = old_ops[key], new_ops[other]
                if key[0] == other[0] and a.get('operationId') and a['operationId'] == b.get('operationId'):
                    score = _similarity(a, b)
                    if score >= 0.7:
                        alike = difflib.SequenceMatcher(None, key[1], other[1]).ratio()
                        scored.append((score, alike, key, other))
        return _best_pairs(scored)

    @staticmethod
    def _rename_refs(node, names):
        """Point references at the new names, so a rename is reported only once."""
        items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
        for key, value in items:
            if isinstance(value, str):
                start, _, name = value.rpartition('/')
                if name in names and start.endswith('components/schemas'):
                    node[key] = f'{start}/{names[name]}'
            else:
                SpecDiff._rename_refs(value, names)

    # -- everything outside paths and schemas --------------------------------

    @staticmethod
    def _diff_rest(old, new):
        changes = []

        def compare(a, b, label):
            for key in sorted(a.keys() | b.keys()):
                name = f'{label}{key}'
                if _unordered(a.get(key)) == _unordered(b.get(key)) and (key in a) == (key in b) or name in ('paths', 'components.schemas'):
                    continue
                if name in ('components', 'info') or name.startswith('components.'):
                    if isinstance(a.get(key, {}), dict) and isinstance(b.get(key, {}), dict) \
                            and name.count('.') < 2:
                        compare(a.get(key) or {}, b.get(key) or {}, name + '.')
                        continue
                if key == 'description':
                    changes.extend(Change('~', name.rpartition('.')[0], text, 'docs')
                                   for text in _text_changes(a.get(key), b.get(key), key))
                elif key not in a:
                    changes.append(Change('+', name, _short(b[key]), 'api'))
                elif key not in b:
                    changes.append(Change('-', name, '', 'api'))
                else:
                    changes.append(Change('~', name, _arrow(a[key], b[key]), 'api'))

        compare(old, new, '')

        # Path entries that are not operations (rare, but must not go missing)
        def extras(spec):
            return {path: ({k: v for k, v in item.items() if k not in METHODS + ('parameters',)}
                           if isinstance(item, dict) else item,
                           isinstance(item, dict) and any(m in item for m in METHODS))
                    for path, item in (spec.get('paths') or {}).items()}
        a, b = extras(old), extras(new)
        for path in sorted(a.keys() | b.keys()):
            if path not in a or path not in b:
                if not (a.get(path) or b.get(path))[1]:
                    changes.append(Change('+' if path in b else '-', path, 'path without endpoints', 'api'))
            elif _unordered(a[path][0]) != _unordered(b[path][0]):
                changes.append(Change('~', path, 'path settings changed', 'api'))
        return changes

    @staticmethod
    def _schema_usage(spec, operations):
        """{schema name: [endpoints that use it, directly or through others]}"""
        schemas = (spec.get('components') or {}).get('schemas') or {}
        direct = {name: set(_refs(body)) for name, body in schemas.items()}
        usage = {}
        for key, operation in operations.items():
            queue, seen = list(_refs(operation)), set()
            while queue:
                name = queue.pop()
                if name not in seen:
                    seen.add(name)
                    usage.setdefault(name, []).append(key)
                    queue.extend(direct.get(name, ()))
        return usage

    def used_by(self, schema):
        return self._usage.get(schema, [])

    def values(self, schema):
        """' (panel, camera)' for a new schema that is a list of allowed values."""
        body = self._new_schemas.get(schema)
        values = body.get('enum') if isinstance(body, dict) else None
        return f" ({_short(', '.join(map(str, values)), 100)})" if values else ''

    # -- overall ------------------------------------------------------------

    def split(self, changed):
        """Separate real changes from entries where only wording changed."""
        real, wording = OrderedDict(), OrderedDict()
        for key, changes in changed.items():
            target = real if any(c.kind == 'api' for c in changes) else wording
            target[key] = changes
        return real, wording

    def __bool__(self):
        return any([self.endpoints_added, self.endpoints_removed, self.endpoints_renamed,
                    self.endpoints_changed, self.schemas_added, self.schemas_removed,
                    self.schemas_renamed, self.schemas_changed, self.other])


def _best_pairs(scored):
    pairs = {}
    for *_, name, other in sorted(scored, key=lambda s: s[:2], reverse=True):
        if name not in pairs and other not in pairs.values():
            pairs[name] = other
    return pairs


def _unique(changes):
    changes = list(OrderedDict.fromkeys(changes))
    return [c for c in changes if c.kind != 'title'] or changes


# --------------------------------------------------------------------------
# Writing the commit message
# --------------------------------------------------------------------------

def _rename_prefix(old_path, new_path):
    """The part that differs: (/a/x/{id}, /a/y/{id}) -> (/a/x, /a/y)."""
    a, b = old_path.split('/'), new_path.split('/')
    while len(a) > 2 and len(b) > 2 and a[-1] == b[-1]:
        a.pop()
        b.pop()
    return '/'.join(a), '/'.join(b)


def _common_path(paths):
    parts = [p.split('/') for p in paths]
    shared = []
    for group in zip(*parts):
        if len(set(group)) > 1:
            break
        shared.append(group[0])
    return '/'.join(shared)


def _as_action(change, target):
    """One change as an instruction, longest first: 'Add response 502 to GET /x'."""
    if change.detail in ('now required', 'now optional'):
        spot = f'{target}.{change.where}' if ' param ' not in change.where else f'{change.where} of {target}'
        return [f"Make {spot} {change.detail.split()[1]}"]
    if change.op == '~':
        if change.where and ' ' not in target + change.where:
            return [f'Change {target}.{_line(change)}', f'Change {target}.{change.where}']
        return [f'Change {target}: {_line(change)}',
                f'Change {change.where} in {target}' if change.where else f'Change {target}']
    verb, link = ('Add', 'to') if change.op == '+' else ('Remove', 'from')
    if change.detail.startswith('allowed value'):
        place = f'{target}.{change.where}' if change.where else target
        return [f'{verb} {change.detail} {link} {place}', f'{verb} allowed values {link} {place}']
    what = change.where or change.detail
    if ' ' not in what:
        what = f'field {what}'
    return [f'{verb} {what} {link} {target}']


def _marks(changes):
    """Changed fields in short form, longest first: '+address, -dispatch_enabled'."""
    names = []
    for change in changes:
        field = change.where.split(' ')[-1] or change.detail.split(' ')[0]
        names.append(change.op + field)
    names = list(OrderedDict.fromkeys(names))
    for shown in range(len(names), 0, -1):
        yield ', '.join(names[:shown] + (['...'] if shown < len(names) else []))


def _areas(paths):
    """Shared prefixes, one per product area: ['/v2/cameras/helix', '/v2/guest']."""
    groups = OrderedDict()
    for path in paths:
        groups.setdefault(tuple(path.split('/')[1:3]), []).append(path)
    return [_common_path(group) or '/' + '/'.join(area) for area, group in groups.items()]


def _listed(prefix, names, limit):
    """'<prefix> A, B +3 more', longest version that fits first."""
    for shown in range(len(names), 0, -1):
        rest = f' +{len(names) - shown} more' if shown < len(names) else ''
        text = f"{prefix} {', '.join(names[:shown])}{rest}"
        if len(text) <= limit:
            yield text


def _subject_candidates(diff, limit):
    """One list per kind of change, each ordered from most to least detailed."""
    def endpoint(verb, keys):
        if len(keys) == 1:
            method, path = keys[0]
            title = diff.summaries.get(keys[0])
            if title:
                yield f'{verb} endpoint {method} {path} ({title})'
            yield f'{verb} endpoint {method} {path}'
        elif keys:
            areas = _areas([p for _, p in keys])
            yield f"{verb} {len(keys)} endpoints under {', '.join(areas)}"
            broad = ['/' + '/'.join(a.split('/')[1:3]) for a in areas]
            yield f"{verb} {len(keys)} endpoints under {', '.join(broad)}"
            yield from _listed(f'{verb} {len(keys)} endpoints in {len(broad)} areas:', broad, limit)
        if keys:
            yield f'{verb} {_plural(len(keys), "endpoint")}'

    def renamed():
        pairs = diff.endpoints_renamed
        if pairs:
            prefixes = {_rename_prefix(a[1], b[1]) for a, b in pairs.items()}
            count = _plural(len(pairs), 'endpoint')
            if len(prefixes) == 1:
                a, b = prefixes.pop()
                yield f'Rename {count}: {a} -> {b}'
                tail_a, tail_b = a.rsplit('/', 1)[-1], b.rsplit('/', 1)[-1]
                yield f'Rename {count}: {tail_a} -> {tail_b}'
            yield f'Rename {count}'

    def schema(verb, names):
        if names:
            yield from _listed(f"{verb} schema" if len(names) == 1 else f'{verb} {len(names)} schemas:', names, limit)
            yield f'{verb} {_plural(len(names), "schema")}'

    def updated(wanted):
        for noun, changed, name in (
                ('endpoint', diff.split(diff.endpoints_changed)[0], ' '.join),
                ('schema', diff.split(diff.schemas_changed)[0], str)):
            # Endpoints already listed as renamed don't count twice
            keys = [k for k in changed if k not in diff.endpoints_renamed.values()
                    and k not in diff.schemas_renamed.values()]
            if not keys or noun != wanted:
                continue
            options = []
            if len(keys) == 1:
                changes = [c for c in changed[keys[0]] if c.kind == 'api']
                if len(changes) == 1:
                    options += _as_action(changes[0], name(keys[0]))
                options += [f'Update {noun} {name(keys[0])} ({marks})' for marks in _marks(changes)]
                options.append(f'Update {noun} {name(keys[0])}')
            elif noun == 'schema':
                options += _listed(f'Update {len(keys)} schemas:', keys, limit)
            else:
                parts = {c.where.split(' ')[0] for k in keys for c in changed[k] if c.kind == 'api'}
                part = {'response': 'responses', 'query': 'query params'}.get(''.join(parts))
                if part:
                    options.append(f'Update {part} of {len(keys)} endpoints')
            options.append(f'Update {_plural(len(keys), noun)}')
            yield options

    clauses = [list(c) for c in (
        renamed(), endpoint('Add', diff.endpoints_added), endpoint('Remove', diff.endpoints_removed))]
    clauses += list(updated('endpoint'))
    clauses += [list(c) for c in (
        schema('Add', diff.schemas_added), schema('Remove', diff.schemas_removed))]
    if diff.schemas_renamed:
        first = next(iter(diff.schemas_renamed.items()))
        clauses.append(([f'Rename schema {first[0]} -> {first[1]}'] if len(diff.schemas_renamed) == 1 else [])
                       + [f'Rename {_plural(len(diff.schemas_renamed), "schema")}'])
    clauses += list(updated('schema'))
    settings = [c for c in diff.other if c.kind == 'api']
    if settings:
        change = settings[0]
        verb = {'+': 'Add', '-': 'Remove', '~': 'Change'}[change.op]
        extra = f' and {len(settings) - 1} more' if len(settings) > 1 else ''
        clauses.append(([f'{verb} {change.where}{extra}: {change.detail}'] if change.detail else [])
                       + [f'{verb} {change.where}{extra}'])
    clauses = [c for c in clauses if c]

    if not clauses:
        wording = list(diff.endpoints_changed) + list(diff.schemas_changed)
        if wording:
            names = [' '.join(k) if isinstance(k, tuple) else k for k in wording]
            clauses.append(list(_listed('Update docs for', names, limit)) + [f'Update docs in {len(names)} places'])
        elif diff.other:
            clauses.append(['Update docs for the API as a whole'])

    return clauses


def _summary(diff, limit):
    """What changed in at most `limit` characters, most important first."""
    clauses = _subject_candidates(diff, limit)
    if not clauses:
        return 'Reorder OpenAPI spec (no content changes)'

    def extend(subject):
        """Append as many of the other clauses as fit."""
        used = 1
        for options in clauses[1:]:
            for option in options:
                joined = f'{subject}; {option[0].lower()}{option[1:]}'
                if len(joined) <= limit:
                    subject, used = joined, used + 1
                    break
        return subject, used

    first = [c for c in clauses[0] if len(c) <= limit] or [clauses[0][-1][:limit]]
    starts = first[:1]
    if len(clauses) > 1:
        if len(first) > 1 and first[0].startswith(first[1]):
            starts = first[:2]  # an endpoint's title can go to make room for the rest
        elif first[0].endswith(' more'):
            starts = first[-1:]  # a cut-off list of names says less than the next change
    subject = max((extend(c) for c in starts), key=lambda result: result[1])[0]
    return ' '.join(subject.split())  # names and titles can contain line breaks


def _line(change):
    text = ': '.join(filter(None, [change.where, change.detail]))
    return text


def _mirrors(diff, schema, changes):
    """
    Query-string schemas (e.g. CameraInfoRequestV2) repeat the parameters of an
    endpoint. If this one changed in exactly the same way, return that endpoint.
    """
    def plain(change):
        where = re.sub(r'^(query|path|header|cookie) param ', '', change.where)
        return (change.op, where, change.detail)

    if diff.used_by(schema):
        return None
    twins = [key for key, others in diff.endpoints_changed.items()
             if {plain(c) for c in changes} <= {plain(c) for c in others if ' param ' in c.where}]

    def likeness(key):
        version = schema[-2:].lower() in key[1].split('/')
        return version, difflib.SequenceMatcher(None, schema.lower(), key[1].lower()).ratio()
    return max(twins, key=likeness, default=None)


# One line of the message. action: add, remove, change or rename.
# noun: 'endpoint' or 'schema' for a whole one, 'part' for something inside one.
Item = namedtuple('Item', 'action noun kind areas text names')


def _area(path):
    """Product area of a path: /v2/cameras/helix/events -> cameras."""
    for part in path.split('/'):
        if part and part not in ('core', 'stream') and not re.fullmatch(r'v\d+|\{.*\}', part):
            return part if re.fullmatch(r'[\w-]{1,20}', part) else 'api'
    return 'api'


def _part_items(diff, changed, noun):
    """Lines for changes inside endpoints or schemas; identical ones are merged."""
    groups = OrderedDict()
    for key, changes in changed.items():
        name = ' '.join(key) if noun == 'endpoint' else key
        areas = {_area(key[1])} if noun == 'endpoint' else {_area(k[1]) for k in diff.used_by(key)}
        twin = _mirrors(diff, key, changes) if noun == 'schema' else None
        if twin:
            kind = 'api' if any(c.kind == 'api' for c in changes) else 'docs'
            lines = [('change', kind, f"same change as {' '.join(twin)}")]
        else:
            lines = []
            # Updated examples only follow the real change, so skip them next to one
            for change in [c for c in changes if c.kind != 'example'] or changes:
                if change.op == '~':
                    text = _line(change)
                elif change.detail.startswith('allowed value'):
                    text = change.detail + (f' for {change.where}' if change.where else '')
                else:
                    text = ('field ' if noun == 'schema' else '') + change.where \
                        + (f' ({change.detail})' if change.detail else '')
                lines.append(({'+': 'add', '-': 'remove', '~': 'change'}[change.op],
                              'api' if change.kind == 'api' else 'docs', text))
        for line in lines:
            groups.setdefault(line, []).append((name, areas))

    for (action, kind, text), targets in groups.items():
        names = [name for name, _ in targets]
        target = names[0] if len(names) == 1 else _plural(len(names), noun)
        text = {'add': f'{text} in {target}', 'remove': f'{text} from {target}',
                'change': f'{target}: {text}'}[action]
        yield Item(action, 'part', kind, set().union(*(areas for _, areas in targets)),
                   text, names if len(names) > 1 else [])


def _items(diff):
    """Every line of the message, endpoints first."""
    def titled(key):
        title = diff.summaries.get(key)
        return ' '.join(key) + (f' ({_short(title, 100)})' if title else '')

    def areas(schema):
        return {_area(key[1]) for key in diff.used_by(schema)}

    renames = OrderedDict()
    for a, b in sorted(diff.endpoints_renamed.items(), key=lambda pair: pair[1][::-1]):
        renames.setdefault(_rename_prefix(a[1], b[1]), []).append(b)
    for (a, b), keys in renames.items():
        yield Item('rename', 'endpoint', 'api', {_area(b)},
                   f"{_plural(len(keys), 'endpoint')}: {a} -> {b}", [titled(k) for k in keys])
    for action, keys in (('add', diff.endpoints_added), ('remove', diff.endpoints_removed)):
        for key in keys:
            yield Item(action, 'endpoint', 'api', {_area(key[1])}, titled(key), [])
    yield from _part_items(diff, diff.endpoints_changed, 'endpoint')

    for a, b in diff.schemas_renamed.items():
        yield Item('rename', 'schema', 'api', areas(b), f'schema {a} -> {b}', [])
    for name in diff.schemas_added:
        yield Item('add', 'schema', 'api', areas(name), name + diff.values(name), [])
    for name in diff.schemas_removed:
        yield Item('remove', 'schema', 'api', set(), name, [])
    yield from _part_items(diff, diff.schemas_changed, 'schema')

    for change in diff.other:
        yield Item({'+': 'add', '-': 'remove', '~': 'change'}[change.op], 'part',
                   'api' if change.kind == 'api' else 'docs', {'api'}, _line(change), [])


def is_breaking(diff):
    """
    Could this stop existing calls from working? True for removed, renamed or
    newly required things and changed types. A rule of thumb, not a guarantee;
    error responses and schemas that no endpoint uses are left out.
    """
    if diff.endpoints_removed or diff.endpoints_renamed:
        return True
    for changes in diff.endpoints_changed.values():
        for c in changes:
            if c.kind != 'api' or re.match(r'response [45]', c.where):
                continue
            if c.detail.startswith(('type ', 'renamed to', 'no longer has a body')):
                return True
            if ' param ' in c.where and (c.op == '-' or c.detail == 'now required'
                                         or c.op == '+' and ', required' in c.detail):
                return True
    for name, changes in diff.schemas_changed.items():
        if not diff.used_by(name):
            continue
        for c in changes:
            if c.kind == 'api' and (c.op == '-' or c.detail.startswith(('type ', 'renamed to'))):
                return True
            if name in diff.request_schemas and (
                    c.detail == 'now required' or c.op == '+' and ', required' in c.detail):
                return True
    return False


def build_subject(diff):
    """
    Conventional Commits line of at most 72 characters, for example
    'feat(cameras)!: rename 11 endpoints: video_tagging -> helix'.
    """
    items = list(_items(diff))
    api = [i for i in items if i.kind == 'api']
    if not items or all(i.areas == {'api'} and i.noun == 'part' for i in api or items):
        kind = 'chore' if api or not items else 'docs'
    elif not api:
        kind = 'docs'
    else:
        kind = 'feat' if is_breaking(diff) or any(i.action != 'change' for i in api) else 'fix'

    # The area comes from whole endpoints if there are any, else from what is used
    pool = api or items
    pool = [i for i in pool if i.noun == 'endpoint'] or pool
    areas = list(OrderedDict.fromkeys(area for i in pool for area in sorted(i.areas)))
    scope = ','.join(areas) if 1 <= len(areas) <= 2 else 'api' if areas or not items else 'schemas'

    prefix = f"{kind}({scope}){'!' if is_breaking(diff) else ''}: "
    text = _summary(diff, SUBJECT_MAX - len(prefix))
    # "feat(alarms): add 3 endpoints under /v2/alarms" says alarms twice
    text = re.sub(rf' under /v\d+/{re.escape(scope)}(?=;|$)', '', text)
    return prefix + text[0].lower() + text[1:]


def build_message(diff):
    """Subject line, then the changes under Added, Changed, Removed, Documentation."""
    items = list(_items(diff))
    lines = [build_subject(diff), '']
    for title, actions in (('Added', ('add',)), ('Changed', ('change', 'rename')),
                           ('Removed', ('remove',)), ('Documentation', None)):
        chosen = [i for i in items if (i.kind == 'docs' if actions is None
                                       else i.kind == 'api' and i.action in actions)]
        if not chosen:
            continue
        lines.append(title)
        for item in chosen[:LIST_MAX]:
            text = item.text
            if item.action == 'rename':
                text = f'Renamed {text}'
            elif item.noun != 'part':
                text = f'{item.noun} {text}'
            if item.action in ('add', 'remove'):
                text = text[:1].upper() + text[1:]
            lines.append(f'- {text}')
            lines += [f'    {name}' for name in item.names]
        if len(chosen) > LIST_MAX:
            lines.append(f'- ... and {len(chosen) - LIST_MAX} more')
        lines.append('')
    return '\n'.join(lines).rstrip() + '\n'


def describe(old, new):
    """Commit message for the change from spec `old` to spec `new` (dicts)."""
    return build_message(SpecDiff(old, new))


# --------------------------------------------------------------------------
# Command line: describe the change between two git revisions
# --------------------------------------------------------------------------

def load_revision(revision, filename='openapi.json'):
    return json.loads(subprocess.check_output(['git', 'show', f'{revision}:{filename}']))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    print(describe(load_revision(sys.argv[1]), load_revision(sys.argv[2])), end='')
