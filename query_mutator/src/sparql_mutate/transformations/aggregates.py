"""Aggregate transformations (docs/TRANSFORMATIONS.md, "Aggregates" table):
rewrites of the query's projection rather than its `WHERE` pattern.

First entry of `common/docs/QALD9PLUS_TECHNIQUES.md`'s implementation queue:
`COUNT` ("how many"), 25 real QALD-9-plus questions. Needs no
`SchemaProvider` -- unlike `C1`-`C3`/`Superlative`, it adds no new fact, it
changes what the query asks about the facts it already has.
"""

from __future__ import annotations

import dataclasses

from sparql_common import ast_nodes as ast
from .base import (
    Site,
    Transformation,
    all_var_names,
    fresh_var_name,
    is_aggregate_query,
    iter_group_patterns,
)


@dataclasses.dataclass(frozen=True)
class _CountSite(Site):
    """`group` is the root `WHERE` group (unchanged by `apply`); `var` is the
    projected variable to count."""

    var: ast.Var


class CountAnswers(Transformation):
    """Count: replace a single projected variable `?x` with
    `(COUNT(DISTINCT ?x) AS ?count)` -- "which X ...?" becomes "how many X
    ...?". The `WHERE` pattern is untouched.

    Always `COUNT(DISTINCT ...)`, whether or not the seed was
    `SELECT DISTINCT`: a "how many" question counts distinct answers, not
    the duplicate rows a join can produce (QALD-9-plus writes it that way
    too, `COUNT(DISTINCT ?uri)`). The outer `DISTINCT` is dropped -- the
    result is a single row either way.

    Preconditions:

    - a `SELECT` query projecting exactly one plain variable, which occurs
      in `WHERE` (`SELECT *` and multi-variable projections are skipped:
      which variable a "how many" question counts would be a guess);
    - not already an aggregate query (`GROUP BY`, or `COUNT` in the
      projection) -- counting a count isn't a question;
    - no `ORDER BY`, `LIMIT` or `OFFSET`: `LIMIT`/`OFFSET` apply after
      aggregation, so `COUNT` would count every answer and silently drop
      the "top 1" a `Superlative` put there, and `ORDER BY` on a
      non-grouped variable is an error once the query aggregates. So in a
      chain `Count` goes after `C1`-`C3` and never together with
      `Superlative` (which, in turn, skips aggregate queries).

    Tag: `unknown`. The result is one number, not a subset or superset of
    the original rows -- none of the set-relation tags applies, even
    though the number is exactly the size of the original (distinct)
    result set."""

    name = "Count"
    semantic_tag = "unknown"

    def applicable(self, query: ast.Query) -> list[Site]:
        if not isinstance(query.form, ast.SelectQuery):
            return []
        select_query = query.form
        modifier = select_query.modifier
        if (
            modifier.order_by is not None
            or modifier.limit is not None
            or modifier.offset is not None
            or is_aggregate_query(select_query)
        ):
            return []
        clause = select_query.select_clause
        if not (
            isinstance(clause, ast.SelectClauseItems)
            and len(clause.items) == 1
            and isinstance(clause.items[0], ast.SelectVar)
        ):
            return []
        var = clause.items[0].var
        if var.name not in all_var_names(select_query.where):
            return []

        root_group, rebuild = next(iter_group_patterns(query))
        return [_CountSite(group=root_group, rebuild=rebuild, var=var)]

    def apply(self, query: ast.Query, site: Site) -> ast.Query:
        assert isinstance(site, _CountSite)
        select_query = query.form
        assert isinstance(select_query, ast.SelectQuery)

        fresh = fresh_var_name(all_var_names(query), prefix="count")
        count_item = ast.SelectExprAsVar(
            expr=ast.CountCall(distinct=True, arg=ast.VarExpr(var=site.var)),
            var=ast.Var(name=fresh),
        )
        new_form = dataclasses.replace(
            select_query,
            distinct=False,
            select_clause=ast.SelectClauseItems(items=(count_item,)),
        )
        return dataclasses.replace(query, form=new_form)
