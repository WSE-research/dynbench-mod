"""Serialize the AST in ast_nodes.py back into SPARQL text.

Not trying to reproduce the original formatting - only trying to produce text
that reparses to an equal AST (common/docs/PLAN.md phase 1's round-trip requirement).
"""

from __future__ import annotations

from sparql_common import ast_nodes as ast


def serialize(query: ast.Query) -> str:
    parts = [_prologue(query.prologue)]
    if isinstance(query.form, ast.SelectQuery):
        parts.append(_select_query(query.form))
    elif isinstance(query.form, ast.AskQuery):
        parts.append(_ask_query(query.form))
    else:
        raise TypeError(f"Unknown query form: {query.form!r}")
    return "\n".join(p for p in parts if p)


def _prologue(prologue: ast.Prologue) -> str:
    return "\n".join(f"PREFIX {p.prefix} <{p.iri}>" for p in prologue.prefixes)


def _select_query(q: ast.SelectQuery) -> str:
    head = "SELECT "
    if q.distinct:
        head += "DISTINCT "
    head += _select_clause(q.select_clause)
    lines = [head, "WHERE {", _group_graph_pattern(q.where, indent=2), "}"]
    modifier = _solution_modifier(q.modifier)
    if modifier:
        lines.append(modifier)
    return "\n".join(lines)


def _ask_query(q: ast.AskQuery) -> str:
    return "ASK {\n" + _group_graph_pattern(q.where, indent=2) + "\n}"


def _select_clause(clause: ast.SelectClause) -> str:
    if isinstance(clause, ast.SelectClauseAll):
        return "*"
    return " ".join(_select_item(item) for item in clause.items)


def _select_item(item: ast.SelectItem) -> str:
    if isinstance(item, ast.SelectVar):
        return _var(item.var)
    return f"({_expression(item.expr)} AS {_var(item.var)})"


def _solution_modifier(mod: ast.SolutionModifier) -> str:
    lines = []
    if mod.group_by:
        lines.append("GROUP BY " + " ".join(_var(v) for v in mod.group_by))
    if mod.having is not None:
        lines.append(f"HAVING ({_expression(mod.having)})")
    if mod.order_by:
        lines.append("ORDER BY " + " ".join(_order_condition(c) for c in mod.order_by))
    if mod.limit is not None:
        lines.append(f"LIMIT {mod.limit}")
    if mod.offset is not None:
        lines.append(f"OFFSET {mod.offset}")
    return "\n".join(lines)


def _order_condition(c: ast.OrderCondition) -> str:
    expr = _expression(c.expr)
    if c.direction == "ASC":
        return f"ASC({expr})"
    if c.direction == "DESC":
        return f"DESC({expr})"
    return expr


def _group_graph_pattern(group: ast.GroupGraphPattern, indent: int) -> str:
    pad = " " * indent
    lines = [pad + _graph_pattern_elt(elt, indent) for elt in group.elements]
    return "\n".join(lines)


def _graph_pattern_elt(elt: ast.GraphPatternElt, indent: int) -> str:
    if isinstance(elt, ast.TriplesBlock):
        return _triples_block(elt)
    if isinstance(elt, ast.OptionalPattern):
        return (
            "OPTIONAL {\n"
            + _group_graph_pattern(elt.pattern, indent + 2)
            + "\n" + " " * indent + "}"
        )
    if isinstance(elt, ast.GroupOrUnionPattern):
        branches = [
            "{\n" + _group_graph_pattern(b, indent + 2) + "\n" + " " * indent + "}"
            for b in elt.branches
        ]
        return (" UNION ").join(branches)
    if isinstance(elt, ast.MinusPattern):
        return (
            "MINUS {\n"
            + _group_graph_pattern(elt.pattern, indent + 2)
            + "\n" + " " * indent + "}"
        )
    if isinstance(elt, ast.GraphPattern):
        return (
            f"GRAPH {_term(elt.graph)} {{\n"
            + _group_graph_pattern(elt.pattern, indent + 2)
            + "\n" + " " * indent + "}"
        )
    if isinstance(elt, ast.FilterPattern):
        return f"FILTER ({_expression(elt.constraint)})"
    if isinstance(elt, ast.BindPattern):
        return f"BIND ({_expression(elt.expr)} AS {_var(elt.var)})"
    if isinstance(elt, ast.SubSelectPattern):
        inner = _select_query(elt.query)
        padded = "\n".join(" " * (indent + 2) + line for line in inner.split("\n"))
        return "{\n" + padded + "\n" + " " * indent + "}"
    raise TypeError(f"Unknown graph pattern element: {elt!r}")


def _triples_block(block: ast.TriplesBlock) -> str:
    return " .\n  ".join(_triples_same_subject(t) for t in block.triples) + " ."


def _triples_same_subject(t: ast.TriplesSameSubject) -> str:
    subj = _term(t.subject)
    verb_objs = " ;\n      ".join(_verb_objects(vo) for vo in t.property_list)
    return f"{subj} {verb_objs}"


def _verb_objects(vo: ast.VerbObjects) -> str:
    verb = _verb(vo.verb)
    objects = ", ".join(_term(o) for o in vo.objects)
    return f"{verb} {objects}"


def _verb(verb: ast.Verb) -> str:
    if isinstance(verb, ast.RdfTypeAbbrev):
        return "a"
    return _path(verb)


def _path(path: ast.Path) -> str:
    if isinstance(path, ast.PathIRI):
        return _iri(path.iri)
    if isinstance(path, ast.PathInverse):
        return f"^{_path(path.path)}"
    if isinstance(path, ast.PathGroup):
        return f"({_path(path.path)})"
    if isinstance(path, ast.PathMod):
        return f"{_path(path.path)}{path.mod}"
    if isinstance(path, ast.PathSeq):
        return f"{_path(path.left)}/{_path(path.right)}"
    if isinstance(path, ast.PathAlt):
        return f"{_path(path.left)}|{_path(path.right)}"
    raise TypeError(f"Unknown path node: {path!r}")


def _term(term: ast.Term) -> str:
    if isinstance(term, ast.Var):
        return _var(term)
    if isinstance(term, ast.IRI):
        return _iri(term)
    if isinstance(term, ast.Literal_):
        return _literal(term)
    raise TypeError(f"Unknown term: {term!r}")


def _var(var: ast.Var) -> str:
    return f"?{var.name}"


def _iri(iri: ast.IRI) -> str:
    if iri.kind == "full":
        return f"<{iri.text}>"
    return iri.text


def _literal(lit: ast.Literal_) -> str:
    q = lit.quote
    text = f"{q}{lit.value}{q}"
    if lit.datatype is not None:
        return f"{text}^^{_iri(lit.datatype)}"
    if lit.langtag is not None:
        return f"{text}{lit.langtag}"
    return text


def _expression(expr: ast.Expression) -> str:
    if isinstance(expr, ast.VarExpr):
        return _var(expr.var)
    if isinstance(expr, ast.LiteralExpr):
        return _literal(expr.literal)
    if isinstance(expr, ast.ParenExpr):
        return f"({_expression(expr.inner)})"
    if isinstance(expr, ast.NotExpr):
        return f"!{_expression(expr.operand)}"
    if isinstance(expr, ast.BinaryExpr):
        return f"{_expression(expr.left)} {expr.op} {_expression(expr.right)}"
    if isinstance(expr, ast.BoundCall):
        return f"BOUND({_var(expr.var)})"
    if isinstance(expr, ast.CountCall):
        distinct = "DISTINCT " if expr.distinct else ""
        return f"COUNT({distinct}{_expression(expr.arg)})"
    if isinstance(expr, ast.CountStarCall):
        distinct = "DISTINCT " if expr.distinct else ""
        return f"COUNT({distinct}*)"
    if isinstance(expr, ast.FuncCall):
        return f"{expr.name}({_expression(expr.arg)})"
    raise TypeError(f"Unknown expression node: {expr!r}")
