"""Parse SPARQL text (the grammar.lark subset) into the AST in ast_nodes.py."""

from __future__ import annotations

from pathlib import Path

from lark import Lark, Token, Transformer, v_args

from sparql_common import ast_nodes as ast

_GRAMMAR_PATH = Path(__file__).with_name("grammar.lark")
_parser = Lark(
    _GRAMMAR_PATH.read_text(), start="start", parser="earley",
    maybe_placeholders=True,
)


def _unquote(tok: Token) -> tuple[str, str]:
    text = str(tok)
    quote = text[0]
    return text[1:-1], quote


@v_args(inline=True)
class _ToAst(Transformer):
    # --- terms ---

    def var(self, tok: Token) -> ast.Var:
        return ast.Var(str(tok)[1:])

    def iri_full(self, tok: Token) -> ast.IRI:
        return ast.IRI("full", str(tok)[1:-1])

    def iri_prefixed(self, tok: Token) -> ast.IRI:
        return ast.IRI("prefixed", str(tok))

    def iri(self, value: ast.IRI) -> ast.IRI:
        return value

    def term_iri(self, iri: ast.IRI) -> ast.IRI:
        return iri

    def term_literal(self, lit: ast.Literal_) -> ast.Literal_:
        return lit

    def var_or_term(self, value):
        return value

    def var_or_iri(self, value):
        return value

    def plain_literal(self, tok: Token) -> ast.Literal_:
        value, quote = _unquote(tok)
        return ast.Literal_(value, quote)

    def typed_literal(self, tok: Token, iri: ast.IRI) -> ast.Literal_:
        value, quote = _unquote(tok)
        return ast.Literal_(value, quote, datatype=iri)

    def lang_literal(self, tok: Token, lang: Token) -> ast.Literal_:
        value, quote = _unquote(tok)
        return ast.Literal_(value, quote, langtag=str(lang))

    # --- property paths ---

    def path_iri(self, iri: ast.IRI) -> ast.PathIRI:
        return ast.PathIRI(iri)

    def path_inverse(self, path) -> ast.PathInverse:
        return ast.PathInverse(path)

    def path_group(self, path) -> ast.PathGroup:
        return ast.PathGroup(path)

    def path_primary(self, value):
        return value

    def path_elt(self, primary, mod: str | None = None):
        if mod is None:
            return primary
        return ast.PathMod(primary, mod)

    def mod_star(self) -> str:
        return "*"

    def mod_plus(self) -> str:
        return "+"

    def mod_opt(self) -> str:
        return "?"

    def path_seq(self, *elts):
        result = elts[0]
        for nxt in elts[1:]:
            result = ast.PathSeq(result, nxt)
        return result

    def path_alt(self, *seqs):
        result = seqs[0]
        for nxt in seqs[1:]:
            result = ast.PathAlt(result, nxt)
        return result

    def path(self, value):
        return value

    def rdf_type_verb(self) -> ast.RdfTypeAbbrev:
        return ast.RdfTypeAbbrev()

    def verb(self, value):
        return value

    # --- triples ---

    def object_list(self, *terms) -> tuple:
        return tuple(terms)

    def verb_objects(self, verb, objects: tuple) -> ast.VerbObjects:
        return ast.VerbObjects(verb, objects)

    def property_list(self, *items) -> tuple:
        return tuple(item for item in items if item is not None)

    def triples_same_subject(self, subject, property_list: tuple) -> ast.TriplesSameSubject:
        return ast.TriplesSameSubject(subject, property_list)

    def triples_block(self, *triples) -> ast.TriplesBlock:
        return ast.TriplesBlock(tuple(triples))

    # --- expressions ---

    def var_expr(self, var: ast.Var) -> ast.VarExpr:
        return ast.VarExpr(var)

    def literal_expr(self, lit: ast.Literal_) -> ast.LiteralExpr:
        return ast.LiteralExpr(lit)

    def paren_expr(self, inner) -> ast.ParenExpr:
        return ast.ParenExpr(inner)

    def not_expr(self, operand) -> ast.NotExpr:
        return ast.NotExpr(operand)

    def primary_expr(self, value):
        return value

    def unary_expr(self, value):
        return value

    def comparison(self, op: Token, right) -> tuple[str, object]:
        return (str(op), right)

    def additive_expr(self, first, *rest):
        result = first
        for op, operand in zip(rest[::2], rest[1::2]):
            result = ast.BinaryExpr(str(op), result, operand)
        return result

    def func_call(self, name: Token, arg) -> ast.FuncCall:
        return ast.FuncCall(str(name).upper(), arg)

    def value_expr(self, left, comparison: tuple[str, object] | None = None):
        if comparison is None:
            return left
        op, right = comparison
        return ast.BinaryExpr(op, left, right)

    def conditional_and_expr(self, *values):
        result = values[0]
        for nxt in values[1:]:
            result = ast.BinaryExpr("&&", result, nxt)
        return result

    def conditional_or_expr(self, *values):
        result = values[0]
        for nxt in values[1:]:
            result = ast.BinaryExpr("||", result, nxt)
        return result

    def expression(self, value):
        return value

    def bound_call(self, var: ast.Var) -> ast.BoundCall:
        return ast.BoundCall(var)

    def count_star_call(self, distinct: Token | None = None) -> ast.CountStarCall:
        return ast.CountStarCall(distinct is not None)

    def count_call(self, distinct: Token | None, expr) -> ast.CountCall:
        return ast.CountCall(distinct is not None, expr)

    def built_in_call(self, value):
        return value

    # --- graph patterns ---

    def filter_pattern(self, expr) -> ast.FilterPattern:
        return ast.FilterPattern(expr)

    def bind_pattern(self, expr, var: ast.Var) -> ast.BindPattern:
        return ast.BindPattern(expr, var)

    def optional_pattern(self, group: ast.GroupGraphPattern) -> ast.OptionalPattern:
        return ast.OptionalPattern(group)

    def group_or_union_pattern(self, *groups: ast.GroupGraphPattern) -> ast.GroupOrUnionPattern:
        return ast.GroupOrUnionPattern(tuple(groups))

    def minus_pattern(self, group: ast.GroupGraphPattern) -> ast.MinusPattern:
        return ast.MinusPattern(group)

    def graph_pattern(self, graph, group: ast.GroupGraphPattern) -> ast.GraphPattern:
        return ast.GraphPattern(graph, group)

    def sub_select_pattern(self, select_query: ast.SelectQuery) -> ast.SubSelectPattern:
        return ast.SubSelectPattern(select_query)

    def graph_pattern_elt(self, value):
        return value

    def group_graph_pattern(self, *elements) -> ast.GroupGraphPattern:
        return ast.GroupGraphPattern(tuple(elements))

    # --- select clause / solution modifier ---

    def select_var(self, var: ast.Var) -> ast.SelectVar:
        return ast.SelectVar(var)

    def select_expr_as(self, expr, var: ast.Var) -> ast.SelectExprAsVar:
        return ast.SelectExprAsVar(expr, var)

    def select_all(self) -> ast.SelectClauseAll:
        return ast.SelectClauseAll()

    def select_items(self, *items) -> ast.SelectClauseItems:
        return ast.SelectClauseItems(tuple(items))

    def select_clause(self, value):
        return value

    def where_clause(self, group: ast.GroupGraphPattern) -> ast.GroupGraphPattern:
        return group

    def group_clause(self, *variables: ast.Var) -> tuple:
        return tuple(variables)

    def asc_order(self, expr) -> ast.OrderCondition:
        return ast.OrderCondition("ASC", expr)

    def desc_order(self, expr) -> ast.OrderCondition:
        return ast.OrderCondition("DESC", expr)

    def plain_order(self, expr) -> ast.OrderCondition:
        return ast.OrderCondition(None, expr)

    def order_condition(self, value):
        return value

    def order_clause(self, *conditions) -> tuple:
        return tuple(conditions)

    def limit_clause(self, tok: Token) -> int:
        return int(tok)

    def offset_clause(self, tok: Token) -> int:
        return int(tok)

    def limit_then_offset(self, limit: int, offset: int | None) -> tuple[int | None, int | None]:
        return limit, offset

    def offset_then_limit(self, offset: int, limit: int | None) -> tuple[int | None, int | None]:
        return limit, offset

    def having_clause(self, expr) -> "ast.Expression":
        return expr

    def solution_modifier(self, group_by=None, having=None, order_by=None, limit_offset=None) -> ast.SolutionModifier:
        limit, offset = limit_offset if limit_offset is not None else (None, None)
        return ast.SolutionModifier(group_by, order_by, limit, offset, having)

    # --- query ---

    def select_query(self, distinct: Token | None, select_clause, where, modifier) -> ast.SelectQuery:
        return ast.SelectQuery(distinct is not None, select_clause, where, modifier)

    def ask_query(self, where) -> ast.AskQuery:
        return ast.AskQuery(where)

    def prefix_decl(self, ns: Token, iri: Token) -> ast.PrefixDecl:
        return ast.PrefixDecl(str(ns), str(iri)[1:-1])

    def prologue(self, *decls) -> ast.Prologue:
        return ast.Prologue(tuple(decls))

    def query(self, prologue: ast.Prologue, form) -> ast.Query:
        return ast.Query(prologue, form)

    def start(self, query: ast.Query) -> ast.Query:
        return query


_transformer = _ToAst()


def parse(text: str) -> ast.Query:
    tree = _parser.parse(text)
    return _transformer.transform(tree)
