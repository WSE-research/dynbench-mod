"""Generic SPARQL-to-English question generator (common/docs/JOURNAL.md 2026-09-19, "generic verbalizer" entry).
Builds the English question a query answers via one of its variables, directly from that variable's *own* triples --
there is no per-query or per-"shape" template to author: any query in the shape covered below is phrased the same
way, driven entirely by the lexicon and the query's own AST.

Algorithm: the walk in `_build_question` turns each triple (and each `FILTER`/`MINUS`/`ORDER BY` condition) about the
answer variable into one *conjunct* -- a relation phrase from the lexicon plus its object's label -- in a fixed order:
the base fact first, then further positive conjuncts, then negative ones, then a superlative.
`_render_conjunct_chain` joins them into one clause chain (", and ..." / ", but ..."), and one of the question forms
(`_say_wh`, `_say_list`, `_say_how_many`, ...; section "Question forms") puts a head in front ("Which people",
"Name a few people who", "How many people") and the final punctuation. Tense and number are fixed in each lexicon
template (plural); a question with one answer has its verb phrases and head noun put in the singular first
(`_singularize_verb_phrase`, `_singularize_wh_noun`).

No LLM at runtime: this module is a pure, deterministic function of the
query, the lexicon below, and real label lookups (typically real
`rdfs:label`s from a KG mirror). Preparing the
lexicon itself is ordinary development-time authoring -- an LLM may help
write lexicon entries or labels, the same way it may help write any other
code or comment in this project, but nothing here ever calls one while
generating a question.

Pilot scope, deliberately narrow (matches exactly what `C1`/`C2`/`C3`,
`query_mutator/src/sparql_mutate/transformations/conditions.py`, currently produce): a
query variable typed via `a <Type>` in its own `TriplesBlock`, with each
other triple in that same `TriplesSameSubject` either (a) directly valued
(a constant object), (b) bound to a fresh variable that's then compared to a
literal via a top-level `FILTER(... < ->  ...)` in the same group (the `C1`
"before"/"after" shape), or (c) bound to a fresh variable that's excluded
via a top-level `MINUS` block requiring a specific constant value for the
same predicate (the `C2`/`C3` "elsewhere" shape). The answer variable
as an object is covered only with a constant subject (`dbr:Matterhorn
dbo:firstAscentPerson ?uri`, phrased by the predicate's `inverse_clause`,
`_inverse_conjuncts`, 2026-10-03), and as the value of one named entity's
predicate when `VALUE_QUESTION_LEXICON` has a question for it ("In what year
was Norman Clyde born?", `_value_question`, the `_say_wh_about` question
form). Not covered: `OPTIONAL`/`UNION`,
property paths, multiple `TriplesBlock`s about the same variable, more than
one `FILTER`/`MINUS` per predicate. Extending coverage means extending the
walk in `_build_question` below, not adding question forms -- with one
exception so far: (d) a fresh variable bound via the *same* predicate but
left unconstrained by any `FILTER`, matching the query's top-level
`ORDER BY .. LIMIT 1` (the `AddSuperlativeCondition` shape, 2026-09-20),
renders via `SUPERLATIVE_LEXICON` and the new `_say_base_bare`/
`_say_extra_bare` question forms -- a superlative has
no object to point at at all, a genuinely different shape from (a)-(c),
which is why it needed new forms rather than just a new lexicon table.
(e) A bare `LIMIT k` (k >= 2, no `ORDER BY`/`OFFSET`, 2026-10-08) asks for
some of the answers: "Name a few politicians who attended Universiti
Malaya." (`_list_limit`/`_list_question`, the `_say_list` question
form). The question doesn't say k: a system's answers are checked by
a paired query, not compared to k fixed ones (2026-10-08 decision:
"Name a few", not "Name twenty", "Name some" or "Name few"). Any other `LIMIT` that is not the superlative shape is an error.

"Polish the textual form" pass (2026-09-20 request): two more, purely
cosmetic rewrites applied *after* the walk above has built its conjuncts,
before they're rendered into the clauses -- neither changes which triples are
covered, only how an already-recognized conjunct is phrased. `_pull_adverbial`
folds a curated locative conjunct (`ADVERBIAL_LEXICON`) into a bare PP
attached to the WH head noun via the new `_say_wh_adv` question form
("What companies *in Russia* produce hovercrafts?") instead of a whole
separate finite clause ("... produce hovercrafts, and *are located in*
Russia?"). `_pull_compound_head` folds a curated "kind of thing" conjunct
(`COMPOUND_HEAD_PREDICATES`) into an attributive noun compound on the head
("What *hovercraft* companies ...?") instead of a base clause about it --
no new question form needed, since it only ever changes the `wh` string
textualize.py itself builds. Both are deliberately narrow, curated
allowlists (grow one reviewed entry at a time, like every other lexicon
table here) rather than a blanket rule over `PREDICATE_LEXICON`'s existing
templates: most of those don't compress into a natural bare PP or noun
compound at all (see each table's own comment for why).

A third pass, `_pull_person_class_head` (added 2026-09-21 finding on
the regenerated benchmark), only ever runs on a bare `Who` head: it folds a
curated occupation/profession-style conjunct (`PERSON_CLASS_PREDICATES`)
straight into a *replacement* head noun ("Which *novelists* won the Nobel
Prize in Literature?") instead of leaving it as a separate clause ("...
are novelists") or letting the fourth pass below turn it into a relative
clause ("people that ... are novelists"). No new question form needed,
same reason as `_pull_compound_head`: it only changes the `wh` string this
module builds, before `_say_wh`/`_say_wh_rel` ever sees it.

A fourth pass, `_pull_relative` (added 2026-09-20, the "subordinate clause"
case), handles what's left after the three above: whenever at least two
conjuncts still remain -- unlike the curated passes above, this one needs no
predicate-specific curation, since it is a purely structural rewrite -- it
splits them at the *last* one (in the fixed surface order
`_render_conjunct_chain` renders in), folding everything before it into a
subordinate/relative clause on the WH head noun (the new `_say_wh_rel`
question form) and keeping only the last as the sentence's own finite
main clause: `"What books *that were written by Jack Kerouac* were
released after 1957?"` instead of `"What books were written by Jack
Kerouac, and were released after 1957?"`. Only attempted when no adverbial
already fired (`adv_text is None`): `_say_wh_adv`/`_say_wh_rel` both
modify the WH head noun in their own way, and no real case so far has
needed both on the same question, so composing them stays out of scope
until one actually does. A bare `Who` head becomes "Which people" once a
relative clause is needed (`Who that ...?` isn't grammatical, unlike `What
companies that ...?`), reusing `CLASS_LEXICON`'s `dbo:Person -> "people"`
entry that was otherwise unreachable.

A separate, leaf-level rewrite (not one of the four conjunct-list passes
above, since it never touches which conjuncts exist or how they're ordered):
`_render_label` (2026-09-21 finding) prefixes a named individual's
label with "the" when `_needs_definite_article` says English requires it
("won *the* Nobel Prize in Literature", "in *the* United Kingdom") --
checking a curated per-entity override first, then a general suffix
heuristic on the label's own head word (see `DEFINITE_ARTICLE_OVERRIDES`/
`_DEFINITE_ARTICLE_SUFFIXES` for why the two are split). Never fires for a
class-denoting entity, which `_render_label` already turns into a bare
plural noun before this would run.

(e) the query variable is the subject of its own triple(s) but has *no*
`a <Type>` assertion at all (2026-09-21 request) -- the bare
single-predicate shape `SELECT ?uri { ?uri dbo:religion A }`, `A` any
literal, named-individual IRI, or class-denoting IRI. Still one
`PREDICATE_LEXICON` lookup, same as every other case -- the only
difference is `wh`: instead of `_wh_head` picking a class-specific noun
(`CLASS_LEXICON`)/`Who`, it falls back to a fixed, generic "Which
entities" (`_build_question`'s `type_iri=None` branch). Deliberately *not* a
per-predicate guess at the missing class (e.g. defaulting `dbo:religion`
to `dbo:Person`): an earlier pilot already
found that inventing an unverified type restriction is the wrong call,
and this project's own KG mirror shows `dbo:religion` subjects are
countries and ethnic groups as often as people anyway (`kg_provider/data/dbpedia/
dbpedia.ttl`) -- there is no single honest class-specific head to guess.
"""

from __future__ import annotations

import re
from typing import Callable

import inflect

from kg_provider.schema_provider import SchemaProvider
from sparql_common import ast_nodes as ast
from sparql_mutate.transformations.base import iter_group_patterns, resolve_iri
from sparql_mutate.transformations.conditions import _rdf_type_of

# --- Lexicon -------------------------------------------------------------
# One entry needed per predicate/class this project's real KG mirrors use --
# grows the same way `kg_provider/data/dbpedia/dbpedia.ttl` itself grows (common/docs/PLAN.md
# phase 4's policy): a newly-encountered predicate needs one new entry here,
# never a new question form. Every template's "{obj}" placeholder must be
# at the very end of the string (see `_split_template`) -- this pilot's one
# simplifying assumption about English word order. Every template must also
# be *self-contained* (carry its own verb/auxiliary, e.g. "were released
# after {obj}", not "released after {obj}" relying on an earlier conjunct's
# "were" to carry over by ellipsis): `_say_extra`/`_say_neg` can combine
# any two conjuncts in either order (the whole point of the compositional
# redesign), so a template can't assume what, if anything, precedes it.

DBO = "http://dbpedia.org/ontology/"
DBP = "http://dbpedia.org/property/"

PREDICATE_LEXICON: dict[str, dict[str, str]] = {
    DBO
    + "author": {
        "clause": "were written by {obj}",
    },
    DBO
    + "releaseDate": {
        # "were" spelled out here rather than relying on the preceding
        # conjunct's own "were written by" to carry over by ellipsis: that
        # only reads correctly because `author` happens to already be
        # passive, which isn't guaranteed for an arbitrary earlier conjunct
        # once C1-C3 can combine in any order (common/docs/JOURNAL.md 2026-09-19,
        # fixed alongside the new entries below for the same reason).
        "compare_after": "were released after {obj}",
        "compare_before": "were released before {obj}",
    },
    DBO
    + "product": {
        "clause": "produce {obj}",
    },
    DBO
    + "locationCountry": {
        "clause": "are located in {obj}",
        "neg_clause": "are not located in {obj}",
    },
    DBO
    + "award": {
        "clause": "won {obj}",
    },
    DBO
    + "occupation": {
        # No indefinite article (2026-09-20 finding: "Which people ...
        # are a Novelist?" is wrong -- `dbr:Novelist` denotes the *class* of
        # novelists, not one named individual, and every predicate template
        # in this lexicon assumes a plural subject throughout ("are"/
        # "were", never "is"/"was"), so its object must render as a plural
        # common noun with no article ("are novelists"), the same as
        # `dbo:product`'s "produce {obj}" above -- not "are a {obj}", which
        # only agrees with a singular subject. `_render_label` already
        # renders a `KNOWN_CLASS_ENTITIES`-curated object this way; the
        # template just has to stop assuming a singular one.
        "clause": "are {obj}",
        "neg_clause": "are not {obj}",
        # Object position (2026-10-03): "What occupations were held by
        # Andres Levin?".
        "inverse_clause": "were held by {obj}",
        "inverse_neg_clause": "were not held by {obj}",
    },
    # The six entries below aren't exercised by any of C1-C3's three
    # currently-mirrored real cases (common/docs/JOURNAL.md 2026-09-19 "generic
    # verbalizer" entry only needed the six above) -- added proactively so
    # C1/C2 also work the first time they land on one of these, common,
    # real DBpedia predicates, rather than only growing the lexicon
    # reactively one KG-mirror update at a time. Each verified against the
    # live endpoint (2026-09-19): real, well-populated (49K-1.7M triples),
    # and correctly typed (`compare_*` ones sample as `xsd:date` literals,
    # `clause`/`neg_clause` ones as `Place`-typed resources) -- not guessed.
    DBO
    + "birthDate": {  # C1, dbo:Person
        "compare_after": "were born after {obj}",
        "compare_before": "were born before {obj}",
    },
    DBO
    + "deathDate": {  # C1, dbo:Person -- "died" is already a self-contained
        # finite verb (unlike "born"/"released"/"founded", which are passive
        # participles and need their own "were"), no auxiliary needed.
        "compare_after": "died after {obj}",
        "compare_before": "died before {obj}",
    },
    DBO
    + "foundingDate": {  # C1, dbo:Company (or other dbo:Organisation types)
        "compare_after": "were founded after {obj}",
        "compare_before": "were founded before {obj}",
    },
    DBO
    + "birthPlace": {  # C2, dbo:Person
        "clause": "were born in {obj}",
        "neg_clause": "were not born in {obj}",
    },
    DBO
    + "deathPlace": {  # C2, dbo:Person
        "clause": "died in {obj}",
        "neg_clause": "did not die in {obj}",
    },
    DBO
    + "headquarter": {  # C2, dbo:Company (or other dbo:Organisation types)
        "clause": "are headquartered in {obj}",
        "neg_clause": "are not headquartered in {obj}",
    },
    # Entries below (2026-09-19): drafted by a local Ollama model
    # (gemma4:26b -- picked by scripts/lexicon_tournament.py's pairwise
    # tournament over 5 locally-installed models, judged by qwen3.5:122b)
    # [model names in these provenance notes are the Ollama tags used at
    # the time; the LLM backend is now llama.cpp (scripts/_llm.py), where
    # gemma4:26b ~ gemma-4-26B-A4B-it-UD-Q4_K_XL and
    # qwen3.8-flash-next:125b-a6b ~ Qwen3.8-Flash-Next-UD-Q4_K_XL;
    # qwen3.5:122b, qwen3.8:latest (a dense model, not Flash-Next) and
    # llama4:16x17b have no local equivalent any more]
    # for the predicates QALD-9-plus's own DBpedia questions actually use
    # most (scripts/qald9plus_vocab.py), then hand-reviewed before merging
    # here -- an LLM output is data to review, not something this project's
    # "grammaticality by construction" guarantee lets in unread (module
    # docstring). Six of the drafted entries had their relation backwards
    # (the predicate's real direction puts `{obj}` in the *other* semantic
    # role than the model assumed) and were rewritten by hand: `director`,
    # `parent`, `city`, `artist`, `largestCity`, `team`. `numberOfEpisodes`
    # was rejected outright, not fixed: its only natural phrasing needs
    # `{obj}` in the middle ("have {obj} episodes"), which this pilot's
    # trailing-`{obj}`-only design can't express (see the module docstring's
    # "one simplifying assumption"). `numberOfEmployees` hit the same wall
    # in this batch, but was recovered in the larger batch further below
    # once a cross-check model found a trailing-compatible phrasing
    # ("employ {obj}") this batch's own model didn't.
    DBO + "country": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "location": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "starring": {"clause": "star {obj}", "neg_clause": "do not star {obj}"},
    DBO + "spouse": {"clause": "were married to {obj}", "neg_clause": "were not married to {obj}"},
    DBO + "child": {"clause": "had {obj}", "neg_clause": "did not have {obj}"},
    DBO
    + "populationTotal": {
        "clause": "have a population total of {obj}",
        "neg_clause": "do not have a population total of {obj}",
    },
    DBO + "director": {"clause": "were directed by {obj}", "neg_clause": "were not directed by {obj}"},
    DBO
    + "elevation": {"clause": "have an elevation of {obj}", "neg_clause": "do not have an elevation of {obj}"},
    DBO + "height": {"clause": "have a height of {obj}", "neg_clause": "do not have a height of {obj}"},
    DBO + "capital": {"clause": "have {obj}", "neg_clause": "do not have {obj}"},
    DBO + "creator": {"clause": "were created by {obj}", "neg_clause": "were not created by {obj}"},
    DBO
    + "locatedInArea": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "almaMater": {"clause": "attended {obj}", "neg_clause": "did not attend {obj}"},
    DBO
    + "areaTotal": {"clause": "have a total area of {obj}", "neg_clause": "do not have a total area of {obj}"},
    # dbo:parent points from a child to a parent -- the drafted "are parents
    # of {obj}" had this backwards.
    DBO + "parent": {"clause": "are children of {obj}", "neg_clause": "are not children of {obj}"},
    DBO + "type": {"clause": "are classified as {obj}", "neg_clause": "are not classified as {obj}"},
    # dbo:city points from e.g. an airport/university to its city -- the
    # drafted "are cities of {obj}" had this backwards.
    DBO + "city": {"clause": "are in {obj}", "neg_clause": "are not in {obj}"},
    DBO + "currency": {"clause": "use {obj}", "neg_clause": "do not use {obj}"},
    DBO
    + "industry": {
        "clause": "belong to the industry {obj}",
        "neg_clause": "do not belong to the industry {obj}",
    },
    DBO + "targetAirport": {"clause": "have {obj}", "neg_clause": "do not have {obj}"},
    DBO + "date": {"compare_after": "occurred after {obj}", "compare_before": "occurred before {obj}"},
    DBO + "developer": {"clause": "were developed by {obj}", "neg_clause": "were not developed by {obj}"},
    DBO
    + "foundingYear": {
        "compare_after": "were founded after the year {obj}",
        "compare_before": "were founded before the year {obj}",
    },
    DBO + "league": {"clause": "play in {obj}", "neg_clause": "do not play in {obj}"},
    DBO
    + "nationality": {
        # "are citizens of" (2026-10-03, manual check): "Who has the
        # nationality the United States?" doubled the article and read as a
        # form field.
        "clause": "are citizens of {obj}",
        "neg_clause": "are not citizens of {obj}",
        "inverse_clause": "granted nationality to {obj}",
        "inverse_neg_clause": "did not grant nationality to {obj}",
    },
    DBO + "producer": {"clause": "were produced by {obj}", "neg_clause": "were not produced by {obj}"},
    DBO + "publisher": {"clause": "were published by {obj}", "neg_clause": "were not published by {obj}"},
    # dbo:artist points from a work to its performer -- the drafted "are
    # artists of {obj}" had this backwards.
    DBO + "artist": {"clause": "were performed by {obj}", "neg_clause": "were not performed by {obj}"},
    DBO + "budget": {"clause": "had a budget of {obj}", "neg_clause": "did not have a budget of {obj}"},
    DBO + "foundedBy": {"clause": "were founded by {obj}", "neg_clause": "were not founded by {obj}"},
    DBO
    + "governmentType": {
        "clause": "have the government type {obj}",
        "neg_clause": "do not have the government type {obj}",
    },
    # "play", not "use" ("Name a few people who use Guitar.", 2026-10-08).
    DBO + "instrument": {"clause": "play {obj}", "neg_clause": "do not play {obj}"},
    DBO + "knownFor": {"clause": "are known for {obj}", "neg_clause": "are not known for {obj}"},
    DBO + "language": {"clause": "use {obj}", "neg_clause": "do not use {obj}"},
    # dbo:largestCity points from a country/region to its largest city -- the
    # drafted "are the largest cities {obj}" was backwards and missing a
    # preposition.
    DBO
    + "largestCity": {
        "clause": "have {obj} as their largest city",
        "neg_clause": "do not have {obj} as their largest city",
    },
    # dbo:team points from a person to the team they play for -- the drafted
    # "are teams of {obj}" had this backwards.
    DBO + "team": {"clause": "play for {obj}", "neg_clause": "do not play for {obj}"},
    DBO + "timezone": {"clause": "are in timezone {obj}", "neg_clause": "are not in timezone {obj}"},
    DBO + "title": {"clause": "have the title {obj}", "neg_clause": "do not have the title {obj}"},
    # QALD-9-plus batch (2026-09-19): generated with gemma4:26b (the
    # lexicon_tournament.py winner), cross-checked against qwen3.8:latest,
    # qwen3.8-flash-next:125b-a6b, and llama4:16x17b on a sample (Ollama
    # tags; see the llama.cpp mapping above), then hand-
    # corrected where models disagreed and one was clearly right (a backwards
    # relation direction, in most cases -- see common/docs/JOURNAL.md for the specific
    # list). Two entries here (numberOfEmployees, hometown) were originally
    # rejected by the {obj}-must-be-trailing check until a cross-check model
    # found a trailing-compatible phrasing gemma4:26b itself didn't.
    DBO + "abbreviation": {"clause": "are abbreviated as {obj}", "neg_clause": "are not abbreviated as {obj}"},
    # "stopped being active before 2021", "became active after 2002", not "were
    # active until before 2021" / "were active after 2002" (2026-10-08).
    DBO + "activeYearsEndDate": {"compare_after": "stopped being active after {obj}", "compare_before": "stopped being active before {obj}"},
    DBO + "activeYearsEndYear": {"compare_after": "stopped being active after the year {obj}", "compare_before": "stopped being active before the year {obj}"},
    DBO + "activeYearsStartYear": {"compare_after": "became active after the year {obj}", "compare_before": "became active before the year {obj}"},
    DBO + "affiliation": {"clause": "are affiliated with {obj}", "neg_clause": "are not affiliated with {obj}"},
    DBO + "album": {"clause": "were released on the album {obj}", "neg_clause": "were not released on the album {obj}"},
    DBO + "alias": {"clause": "have the alias {obj}", "neg_clause": "do not have the alias {obj}"},
    DBO + "alliance": {"clause": "are in an alliance with {obj}", "neg_clause": "are not in an alliance with {obj}"},
    DBO + "architect": {"clause": "were designed by {obj}", "neg_clause": "were not designed by {obj}"},
    DBO + "architecturalStyle": {"clause": "use the architectural style {obj}", "neg_clause": "do not use the architectural style {obj}"},
    DBO + "areaCode": {"clause": "have the area code {obj}", "neg_clause": "do not have the area code {obj}"},
    DBO + "assembly": {"clause": "were assembled in {obj}", "neg_clause": "were not assembled in {obj}"},
    DBO + "bSide": {"clause": "have a b-side {obj}", "neg_clause": "do not have a b-side {obj}"},
    # Band -> member (live 2026-10-03: `dbr:Sable_Hills dbo:bandMember
    # dbr:Keita_(musician)`), so `?uri` is the band; "were members of" read
    # the relation backwards ("What bands were members of Guitar?").
    DBO + "bandMember": {"clause": "have the member {obj}", "neg_clause": "do not have the member {obj}"},
    DBO + "battle": {"clause": "were involved in {obj}", "neg_clause": "were not involved in {obj}"},
    DBO + "birthName": {"clause": "were born with the name {obj}", "neg_clause": "were not born with the name {obj}"},
    DBO + "birthYear": {"compare_after": "were born after the year {obj}", "compare_before": "were born before the year {obj}"},
    DBO + "capacity": {"clause": "have a capacity of {obj}", "neg_clause": "do not have a capacity of {obj}"},
    DBO + "class": {"clause": "are of the class {obj}", "neg_clause": "are not of the class {obj}"},
    DBO + "coach": {"clause": "were coached by {obj}", "neg_clause": "were not coached by {obj}"},
    DBO + "commander": {"clause": "were commanded by {obj}", "neg_clause": "were not commanded by {obj}"},
    DBO + "completionDate": {"compare_after": "were completed after {obj}", "compare_before": "were completed before {obj}"},
    DBO + "composer": {"clause": "were composed by {obj}", "neg_clause": "were not composed by {obj}"},
    DBO + "conservationStatus": {"clause": "have a conservation status of {obj}", "neg_clause": "do not have a conservation status of {obj}"},
    DBO + "crosses": {"clause": "cross {obj}", "neg_clause": "do not cross {obj}"},
    DBO + "deathCause": {"clause": "died of {obj}", "neg_clause": "did not die of {obj}"},
    DBO + "discoverer": {"clause": "were discovered by {obj}", "neg_clause": "were not discovered by {obj}"},
    DBO + "dissolutionDate": {"compare_after": "were dissolved after {obj}", "compare_before": "were dissolved before {obj}"},
    DBO + "editor": {"clause": "were edited by {obj}", "neg_clause": "were not edited by {obj}"},
    DBO + "education": {"clause": "studied at {obj}", "neg_clause": "did not study at {obj}"},
    DBO + "eruptionYear": {"compare_after": "erupted after the year {obj}", "compare_before": "erupted before the year {obj}"},
    DBO + "ethnicGroup": {"clause": "belong to the ethnic group {obj}", "neg_clause": "do not belong to the ethnic group {obj}"},
    # "work in the field of", not "have" ("Name a few people who have Painting.", 2026-10-08).
    DBO + "field": {"clause": "work in the field of {obj}", "neg_clause": "do not work in the field of {obj}"},
    # Not "were first ascended by {obj}": "What mountains were first
    # ascended by Norman Clyde?" reads as asking for one mountain (his
    # first), though 46 come back (2026-10-03 finding); it stays as a
    # `PREDICATE_VARIANTS` wording. The
    # `inverse_*` templates phrase `?uri` as the *object*: "Who first
    # ascended Matterhorn?" (`_inverse_conjuncts`).
    DBO + "firstAscentPerson": {
        "clause": "had their first ascent made by {obj}",
        "neg_clause": "did not have their first ascent made by {obj}",
        "inverse_clause": "first ascended {obj}",
        "inverse_neg_clause": "did not first ascend {obj}",
    },
    DBO + "formationYear": {"compare_after": "were formed after the year {obj}", "compare_before": "were formed before the year {obj}"},
    DBO + "foundationPlace": {"clause": "were founded in {obj}", "neg_clause": "were not founded in {obj}"},
    DBO + "founder": {"clause": "were founded by {obj}", "neg_clause": "were not founded by {obj}"},
    DBO + "genre": {"clause": "belong to the genre {obj}", "neg_clause": "do not belong to the genre {obj}"},
    DBO + "goldMedalist": {"clause": "were gold medalists in {obj}", "neg_clause": "were not gold medalists in {obj}"},
    DBO + "ground": {"clause": "play their home games at {obj}", "neg_clause": "do not play their home games at {obj}"},
    DBO + "growingGrape": {"clause": "grow {obj}", "neg_clause": "do not grow {obj}"},
    DBO + "hometown": {"clause": "are from {obj}", "neg_clause": "are not from {obj}"},
    DBO + "ideology": {"clause": "follow {obj}", "neg_clause": "do not follow {obj}"},
    DBO + "inflow": {"clause": "have an inflow of {obj}", "neg_clause": "do not have an inflow of {obj}"},
    DBO + "influenced": {"clause": "influenced {obj}", "neg_clause": "did not influence {obj}"},
    DBO + "influencedBy": {"clause": "were influenced by {obj}", "neg_clause": "were not influenced by {obj}"},
    DBO + "ingredient": {"clause": "use {obj}", "neg_clause": "do not use {obj}"},
    DBO + "isPartOf": {"clause": "are parts of {obj}", "neg_clause": "are not parts of {obj}"},
    DBO + "isPartOfMilitaryConflict": {"clause": "were part of military conflict {obj}", "neg_clause": "were not part of military conflict {obj}"},
    DBO + "languageFamily": {"clause": "belong to the language family {obj}", "neg_clause": "do not belong to the language family {obj}"},
    # Not "use {obj}": "What rockets use Cape Canaveral Space Force
    # Station?" (complexity-2 text checks). `inverse_*`, with the
    # `ANSWER_CLASS_LEXICON` head: "What launch sites were used by Falcon
    # 9?" (2026-10-03).
    DBO + "launchSite": {
        "clause": "were launched from {obj}",
        "neg_clause": "were not launched from {obj}",
        "inverse_clause": "were used by {obj}",
        "inverse_neg_clause": "were not used by {obj}",
    },
    DBO + "leader": {"clause": "are led by {obj}", "neg_clause": "are not led by {obj}"},
    DBO + "leaderName": {"clause": "have a leader named {obj}", "neg_clause": "do not have a leader named {obj}"},
    DBO + "leaderTitle": {"clause": "held the leader title {obj}", "neg_clause": "did not hold the leader title {obj}"},
    DBO + "length": {"clause": "have a length of {obj}", "neg_clause": "do not have a length of {obj}"},
    DBO + "literaryGenre": {"clause": "belong to the genre {obj}", "neg_clause": "do not belong to the genre {obj}"},
    DBO + "locationCity": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "mainspan": {"clause": "have a mainspan of {obj}", "neg_clause": "do not have a mainspan of {obj}"},
    DBO + "manager": {"clause": "are managed by {obj}", "neg_clause": "are not managed by {obj}"},
    DBO + "manufacturer": {"clause": "are manufactured by {obj}", "neg_clause": "are not manufactured by {obj}"},
    DBO + "mass": {"clause": "have a mass of {obj}", "neg_clause": "do not have a mass of {obj}"},
    DBO + "maximumDepth": {"clause": "have a maximum depth of {obj}", "neg_clause": "do not have a maximum depth of {obj}"},
    DBO + "mayor": {"clause": "have {obj} as their mayor", "neg_clause": "do not have {obj} as their mayor"},
    DBO + "meanRadius": {"clause": "have a mean radius of {obj}", "neg_clause": "do not have a mean radius of {obj}"},
    DBO + "mission": {"clause": "had the mission {obj}", "neg_clause": "did not have the mission {obj}"},
    DBO + "mountainRange": {"clause": "are part of {obj}", "neg_clause": "are not part of {obj}"},
    DBO + "movement": {"clause": "belong to the movement {obj}", "neg_clause": "do not belong to the movement {obj}"},
    DBO + "museum": {"clause": "are displayed at {obj}", "neg_clause": "are not displayed at {obj}"},
    DBO + "musicBy": {"clause": "were composed by {obj}", "neg_clause": "were not composed by {obj}"},
    DBO + "musicComposer": {"clause": "were composed by {obj}", "neg_clause": "were not composed by {obj}"},
    DBO + "musicalArtist": {"clause": "were performed by {obj}", "neg_clause": "were not performed by {obj}"},
    DBO + "netIncome": {"clause": "had a net income of {obj}", "neg_clause": "did not have a net income of {obj}"},
    DBO + "numberOfEmployees": {"clause": "employ {obj}", "neg_clause": "do not employ {obj}"},
    DBO + "office": {"clause": "held the office {obj}", "neg_clause": "did not hold the office {obj}"},
    DBO + "openingYear": {"compare_after": "were opened after the year {obj}", "compare_before": "were opened before the year {obj}"},
    DBO + "operator": {"clause": "are operated by {obj}", "neg_clause": "are not operated by {obj}"},
    DBO + "origin": {"clause": "are from {obj}", "neg_clause": "are not from {obj}"},
    DBO + "owner": {"clause": "are owned by {obj}", "neg_clause": "are not owned by {obj}"},
    DBO + "party": {"clause": "are members of {obj}", "neg_clause": "are not members of {obj}"},
    DBO + "place": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "portrayer": {"clause": "were portrayed by {obj}", "neg_clause": "were not portrayed by {obj}"},
    DBO + "presenter": {"clause": "were presented by {obj}", "neg_clause": "were not presented by {obj}"},
    DBO + "productionEndYear": {"compare_after": "ended production after the year {obj}", "compare_before": "ended production before the year {obj}"},
    DBO + "productionStartYear": {"compare_after": "were produced after the year {obj}", "compare_before": "were produced before the year {obj}"},
    DBO + "profession": {"clause": "have the profession {obj}", "neg_clause": "do not have the profession {obj}"},
    DBO + "programmingLanguage": {"clause": "are written in {obj}", "neg_clause": "are not written in {obj}"},
    DBO + "publicationDate": {"compare_after": "were published after {obj}", "compare_before": "were published before {obj}"},
    DBO + "races": {"clause": "belong to the races {obj}", "neg_clause": "do not belong to the races {obj}"},
    DBO + "recordLabel": {"clause": "are recorded by {obj}", "neg_clause": "are not recorded by {obj}"},
    DBO + "region": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBO + "religion": {"clause": "practice {obj}", "neg_clause": "do not practice {obj}"},
    DBO + "residence": {"clause": "reside in {obj}", "neg_clause": "do not reside in {obj}"},
    DBO + "result": {"clause": "resulted in {obj}", "neg_clause": "did not result in {obj}"},
    DBO + "revenue": {"clause": "had a revenue of {obj}", "neg_clause": "did not have a revenue of {obj}"},
    DBO + "riverMouth": {"clause": "have a river mouth at {obj}", "neg_clause": "do not have a river mouth at {obj}"},
    DBO + "routeEnd": {"clause": "end at {obj}", "neg_clause": "do not end at {obj}"},
    DBO + "routeStart": {"clause": "start at {obj}", "neg_clause": "do not start at {obj}"},
    DBO + "runtime": {"clause": "have a runtime of {obj}", "neg_clause": "do not have a runtime of {obj}"},
    DBO + "seasonNumber": {"clause": "are season number {obj}", "neg_clause": "are not season number {obj}"},
    DBO + "seatingCapacity": {"clause": "have a seating capacity of {obj}", "neg_clause": "do not have a seating capacity of {obj}"},
    DBO + "series": {"clause": "are part of the series {obj}", "neg_clause": "are not part of the series {obj}"},
    DBO + "sourceCountry": {"clause": "originate from {obj}", "neg_clause": "do not originate from {obj}"},
    DBO + "spokenIn": {"clause": "are spoken in {obj}", "neg_clause": "are not spoken in {obj}"},
    DBO + "state": {"clause": "are in the state of {obj}", "neg_clause": "are not in the state of {obj}"},
    DBO + "subsidiary": {"clause": "are subsidiaries of {obj}", "neg_clause": "are not subsidiaries of {obj}"},
    DBO + "successor": {"clause": "were succeeded by {obj}", "neg_clause": "were not succeeded by {obj}"},
    DBO + "timeZone": {"clause": "are in the time zone {obj}", "neg_clause": "are not in the time zone {obj}"},
    DBO + "vicePresident": {"clause": "were vice presidents of {obj}", "neg_clause": "were not vice presidents of {obj}"},
    DBO + "wavelength": {"clause": "have a wavelength of {obj}", "neg_clause": "do not have a wavelength of {obj}"},
    DBO + "website": {"clause": "have the website {obj}", "neg_clause": "do not have the website {obj}"},
    DBO + "weight": {"clause": "weigh {obj}", "neg_clause": "do not weigh {obj}"},
    DBO + "wikiPageRedirects": {"clause": "redirect to {obj}", "neg_clause": "do not redirect to {obj}"},
    DBO + "wineProduced": {"clause": "produce {obj}", "neg_clause": "do not produce {obj}"},
    DBO + "wineRegion": {"clause": "are wine regions in {obj}", "neg_clause": "are not wine regions in {obj}"},
    DBO + "writer": {"clause": "were written by {obj}", "neg_clause": "were not written by {obj}"},
    DBP + "accessioneudate": {"clause": "were accessioned on {obj}", "neg_clause": "were not accessioned on {obj}"},
    DBP + "admittancedate": {"compare_after": "were admitted after {obj}", "compare_before": "were admitted before {obj}"},
    DBP + "almaMater": {"clause": "were educated at {obj}", "neg_clause": "were not educated at {obj}"},
    DBP + "assembly": {"clause": "consist of {obj}", "neg_clause": "do not consist of {obj}"},
    DBP + "atmosphereComposition": {"clause": "have an atmosphere composition of {obj}", "neg_clause": "do not have an atmosphere composition of {obj}"},
    DBP + "author": {"clause": "were written by {obj}", "neg_clause": "were not written by {obj}"},
    DBP + "awards": {"clause": "were awarded {obj}", "neg_clause": "were not awarded {obj}"},
    DBP + "ballpark": {"clause": "have a capacity of {obj}", "neg_clause": "do not have a capacity of {obj}"},
    DBP + "beginningDate": {"clause": "began on {obj}", "neg_clause": "did not begin on {obj}"},
    DBP + "birthDate": {"clause": "were born on {obj}", "neg_clause": "were not born on {obj}"},
    DBP + "birthName": {"clause": "were born with the name {obj}", "neg_clause": "were not born with the name {obj}"},
    DBP + "borderingstates": {"clause": "border {obj}", "neg_clause": "do not border {obj}"},
    DBP + "borders": {"clause": "border {obj}", "neg_clause": "do not border {obj}"},
    DBP + "breed": {"clause": "are of the breed {obj}", "neg_clause": "are not of the breed {obj}"},
    DBP + "brewery": {"clause": "were brewed in {obj}", "neg_clause": "were not brewed in {obj}"},
    DBP + "burialPlace": {"clause": "were buried in {obj}", "neg_clause": "were not buried in {obj}"},
    DBP + "calories": {"clause": "contain {obj}", "neg_clause": "do not contain {obj}"},
    DBP + "capacity": {"clause": "have a capacity of {obj}", "neg_clause": "do not have a capacity of {obj}"},
    DBP + "carbs": {"clause": "contain {obj}", "neg_clause": "do not contain {obj}"},
    DBP + "children": {"clause": "have {obj}", "neg_clause": "do not have {obj}"},
    DBP + "city": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBP + "conviction": {"clause": "were convicted of {obj}", "neg_clause": "were not convicted of {obj}"},
    DBP + "country": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBP + "crewMembers": {"clause": "have as crew members {obj}", "neg_clause": "do not have as crew members {obj}"},
    DBP + "currencyCode": {"clause": "use {obj}", "neg_clause": "do not use {obj}"},
    DBP + "date": {"compare_after": "were dated after {obj}", "compare_before": "were dated before {obj}"},
    DBP + "deathCause": {"clause": "died from {obj}", "neg_clause": "did not die from {obj}"},
    DBP + "densityrank": {"clause": "have a density rank of {obj}", "neg_clause": "do not have a density rank of {obj}"},
    DBP + "designer": {"clause": "were designed by {obj}", "neg_clause": "were not designed by {obj}"},
    DBP + "draftTeam": {"clause": "have a draft team of {obj}", "neg_clause": "do not have a draft team of {obj}"},
    DBP + "editor": {"clause": "were edited by {obj}", "neg_clause": "were not edited by {obj}"},
    DBP + "elevationM": {"clause": "have an elevation of {obj}", "neg_clause": "do not have an elevation of {obj}"},
    DBP + "employees": {"clause": "employed {obj}", "neg_clause": "did not employ {obj}"},
    DBP + "established": {"clause": "were established in {obj}", "neg_clause": "were not established in {obj}"},
    DBP + "ethnicity": {"clause": "have an ethnicity of {obj}", "neg_clause": "do not have an ethnicity of {obj}"},
    DBP + "fifaMin": {"clause": "have a minimum of {obj}", "neg_clause": "do not have a minimum of {obj}"},
    DBP + "formation": {"clause": "were formed in {obj}", "neg_clause": "were not formed in {obj}"},
    DBP + "foundation": {"clause": "were founded in {obj}", "neg_clause": "were not founded in {obj}"},
    DBP + "founded": {"clause": "were founded in {obj}", "neg_clause": "were not founded in {obj}"},
    DBP + "founders": {"clause": "were founded by {obj}", "neg_clause": "were not founded by {obj}"},
    DBP + "frequentFlyer": {"compare_after": "are members of the frequent flyer group {obj}", "compare_before": "are not members of the frequent flyer group {obj}"},
    DBP + "governor": {"compare_after": "were governors after {obj}", "compare_before": "were governors before {obj}"},
    DBP + "ground": {"clause": "play their home games at {obj}", "neg_clause": "do not play their home games at {obj}"},
    DBP + "hazards": {"clause": "have hazards {obj}", "neg_clause": "do not have hazards {obj}"},
    DBP + "highest": {"clause": "are the highest at {obj}", "neg_clause": "are not the highest at {obj}"},
    DBP + "highlights": {"clause": "feature {obj}", "neg_clause": "do not feature {obj}"},
    DBP + "incumbent": {"clause": "have as incumbent {obj}", "neg_clause": "do not have as incumbent {obj}"},
    DBP + "industry": {"clause": "belong to the industry {obj}", "neg_clause": "do not belong to the industry {obj}"},
    DBP + "launchPad": {"clause": "use {obj}", "neg_clause": "do not use {obj}"},
    DBP + "leader": {"clause": "are led by {obj}", "neg_clause": "are not led by {obj}"},
    DBP + "leaderParty": {"clause": "have {obj} as their leading party", "neg_clause": "do not have {obj} as their leading party"},
    DBP + "length": {"clause": "have a length of {obj}", "neg_clause": "do not have a length of {obj}"},
    DBP + "locationCountry": {"clause": "are located in {obj}", "neg_clause": "are not located in {obj}"},
    DBP + "manufacturer": {"clause": "are manufactured by {obj}", "neg_clause": "are not manufactured by {obj}"},
    DBP + "members": {"clause": "include {obj}", "neg_clause": "do not include {obj}"},
    DBP + "mineral": {"clause": "have mineral {obj}", "neg_clause": "do not have mineral {obj}"},
    DBP + "name": {"clause": "are named {obj}", "neg_clause": "are not named {obj}"},
    # As `dbo:occupation`: the value renders as a plural class noun, so "have
    # the occupation novelists" read wrong (2026-10-08).
    DBP + "occupation": {"clause": "are {obj}", "neg_clause": "are not {obj}"},
    DBP + "office": {"clause": "held the office of {obj}", "neg_clause": "did not hold the office of {obj}"},
    DBP + "populationDensityRank": {"clause": "have a population density rank of {obj}", "neg_clause": "do not have a population density rank of {obj}"},
    DBP + "postalabbreviation": {"clause": "have the postal abbreviation {obj}", "neg_clause": "do not have the postal abbreviation {obj}"},
    DBP + "presidentEnd": {"clause": "ended their term in {obj}", "neg_clause": "did not end their term in {obj}"},
    DBP + "presidentStart": {"clause": "started their terms in {obj}", "neg_clause": "did not start their terms in {obj}"},
    DBP + "programme": {"clause": "are on {obj}", "neg_clause": "are not on {obj}"},
    DBP + "publisher": {"clause": "were published by {obj}", "neg_clause": "were not published by {obj}"},
    DBP + "releaseDate": {"clause": "were released on {obj}", "neg_clause": "were not released on {obj}"},
    DBP + "residence": {"clause": "reside in {obj}", "neg_clause": "do not reside in {obj}"},
    DBP + "satelliteOf": {"clause": "were satellites of {obj}", "neg_clause": "were not satellites of {obj}"},
    DBP + "satellites": {"clause": "have satellites {obj}", "neg_clause": "do not have satellites {obj}"},
    DBP + "shipNamesake": {"clause": "were named after {obj}", "neg_clause": "were not named after {obj}"},
    DBP + "speciality": {"clause": "have a speciality of {obj}", "neg_clause": "do not have a speciality of {obj}"},
    DBP + "species": {"clause": "belong to the species {obj}", "neg_clause": "do not belong to the species {obj}"},
    DBP + "spouse": {"compare_after": "were married after {obj}", "compare_before": "were married before {obj}"},
    DBP + "starring": {"clause": "star in {obj}", "neg_clause": "do not star in {obj}"},
    DBP + "studio": {"clause": "were recorded in {obj}", "neg_clause": "were not recorded in {obj}"},
    DBP + "successor": {"compare_after": "were successors after {obj}", "compare_before": "were successors before {obj}"},
    DBP + "taxon": {"clause": "are classified as {obj}", "neg_clause": "are not classified as {obj}"},
    DBP + "team": {"clause": "played for {obj}", "neg_clause": "did not play for {obj}"},
    DBP + "timezone": {"clause": "are in timezone {obj}", "neg_clause": "are not in timezone {obj}"},
    DBP + "title": {"clause": "are titled {obj}", "neg_clause": "are not titled {obj}"},
    DBP + "trailheads": {"clause": "have trailheads {obj}", "neg_clause": "do not have trailheads {obj}"},
    DBP + "type": {"clause": "are of type {obj}", "neg_clause": "are not of type {obj}"},
    DBP + "voiceactor": {"clause": "were voiced by {obj}", "neg_clause": "were not voiced by {obj}"},
    DBP + "writer": {"clause": "were written by {obj}", "neg_clause": "were not written by {obj}"},
    DBP + "year": {"clause": "occurred in {obj}", "neg_clause": "did not occur in {obj}"},
    DBP + "years": {"clause": "were active during {obj}", "neg_clause": "were not active during {obj}"},
    # Complexity-3 stream (2026-10-03): `DateCondition` values the mutants
    # of `experiments/complexity-3` were dropped for (`lexicon_misses` in its
    # `bases.jsonl`). Live-typed `xsd:gYear`/`xsd:date` on DBpedia.
    DBO + "firstAscentYear": {
        "compare_after": "were first ascended after the year {obj}",
        "compare_before": "were first ascended before the year {obj}",
    },
    DBO + "maidenFlight": {"compare_after": "first flew after {obj}", "compare_before": "first flew before {obj}"},
    DBO + "finalFlight": {"compare_after": "last flew after {obj}", "compare_before": "last flew before {obj}"},
    DBO + "countryOrigin": {"clause": "originate from {obj}", "neg_clause": "do not originate from {obj}"},
    # `dbo:territory` of a military conflict: the place fought over
    # (`dbr:Battle_of_Lojane` -> `dbr:Lojane`, live 2026-10-03).
    DBO + "territory": {"clause": "were fought over {obj}", "neg_clause": "were not fought over {obj}"},
    DBO + "recordDate": {"compare_after": "were recorded after {obj}", "compare_before": "were recorded before {obj}"},
    DBO + "yearOfConstruction": {"compare_after": "were built after {obj}", "compare_before": "were built before {obj}"},
    DBO + "deathYear": {"compare_after": "died after the year {obj}", "compare_before": "died before the year {obj}"},
    DBO + "openingDate": {"compare_after": "were opened after {obj}", "compare_before": "were opened before {obj}"},
    DBO + "closingDate": {"compare_after": "were closed after {obj}", "compare_before": "were closed before {obj}"},
    DBO + "formationDate": {"compare_after": "were formed after {obj}", "compare_before": "were formed before {obj}"},
    DBO + "dissolutionYear": {"compare_after": "were dissolved after the year {obj}", "compare_before": "were dissolved before the year {obj}"},
    DBO + "stateOfOrigin": {"clause": "come from {obj}", "neg_clause": "do not come from {obj}"},
}

#: Alternative wordings per predicate: each variant replaces some keys of
#: the predicate's `PREDICATE_LEXICON` entry and keeps the rest. Variant 0
#: is the `PREDICATE_LEXICON` entry itself; `textualize(..., variant=k)`
#: uses the k-th entry below for every predicate that has one (and the
#: plain entry for the others), `textualize_variants` gives every distinct
#: question (2026-10-03 request).
PREDICATE_VARIANTS: dict[str, list[dict[str, str]]] = {
    # The wording replaced as the default because it can read as one
    # mountain (his first), kept as a variant (2026-10-03 request).
    DBO + "firstAscentPerson": [
        {"clause": "were first ascended by {obj}", "neg_clause": "were not first ascended by {obj}"},
    ],
}


def _predicate_entry(pred_full: str, variant: int = 0) -> "dict[str, str] | None":
    """`pred_full`'s `PREDICATE_LEXICON` entry with its `variant`-th
    `PREDICATE_VARIANTS` wording applied; the plain entry when the
    predicate has no such variant."""

    entry = PREDICATE_LEXICON.get(pred_full)
    variants = PREDICATE_VARIANTS.get(pred_full, [])
    if entry is None or not 0 < variant <= len(variants):
        return entry
    return {**entry, **variants[variant - 1]}


#: The WH head noun for `?uri` when it's the *object* of a predicate rather
#: than the subject -- "What {obj} does/do A practice?" instead of every
#: `PREDICATE_LEXICON` template above, which all assume `?uri` is the
#: subject ("Which people practice {obj}?"). Keyed by predicate, like
#: `PREDICATE_LEXICON`, but the noun here names the predicate's own *range*
#: (what kind of thing an answer is), not the class of the entity the
#: predicate is asserted of -- a property of the predicate itself, fixed
#: once per IRI, unlike `CLASS_LEXICON`'s per-query-class entries.
#:
#: Singular, unlike `CLASS_LEXICON`'s plural convention: `CLASS_LEXICON`
#: names a WH-*subject* class ("Which companies ...?", always plural, since
#: `?uri` ranges over every matching entity), while this table names a
#: single predicate value being asked about ("What religion does A
#: practice?" -- exactly one religion per `A dbo:religion ?uri` row, hence
#: singular "religion" not plural "religions").
#:
#: `stream.py`'s `head_of_answers` reads it for the question head when
#: `?uri` is the object (2026-10-03).
#:
#: Not consumed by `_build_question` -- `?uri`-as-object with a typed head isn't
#: in this pilot's covered shapes (module docstring, "Not covered"). Grows the
#: same one-reviewed-entry-at-a-time way as every other table here.
ANSWER_CLASS_LEXICON: dict[str, str] = {
    DBO + "religion": "religion",
    DBO + "launchSite": "launch site",
    DBO + "occupation": "occupation",  # "What launch sites were used by Falcon 9?" (2026-10-03)
}

#: Superlative wording per predicate, keyed by `ORDER BY` direction ("asc"/
#: "desc") -- the `AddSuperlativeCondition` (`conditions.py`) counterpart to
#: `PREDICATE_LEXICON`, kept as its own table rather than extra keys on
#: `PREDICATE_LEXICON`'s existing entries: unlike `neg_clause` (a mechanical
#: negation of `clause`), the superlative word is genuinely idiomatic --
#: depends on the predicate *and* the direction *and* sometimes what kind of
#: entity it's predicated of (a birth date wants "oldest"/"youngest", a
#: founding/release date wants "earliest"/"most recently founded" -- both
#: dates, different words) -- so it can't be mechanically derived from an
#: existing entry. Every value is a complete, self-contained clause with no
#: trailing object at all (unlike every `PREDICATE_LEXICON` template): a
#: superlative has nothing to point at -- "are the most populous" names no
#: entity, unlike "produce {obj}" -- which is exactly why rendering one
#: needs `_say_base_bare`/`_say_extra_bare` rather than
#: `_say_base`/`_say_extra`'s object argument. Grows the same way
#: `PREDICATE_LEXICON` does -- one entry per orderable predicate actually
#: hit, not attempted exhaustively up front; started here (2026-09-20) with
#: every genuinely date-typed `compare_after`/`compare_before` predicate
#: already in `PREDICATE_LEXICON` (excluding a few whose `compare_*` keys
#: there are historical mislabels for a non-date relation, e.g.
#: `dbp:spouse`/`dbp:successor`/`dbp:governor`/`dbp:frequentFlyer` -- none of
#: those are actually `LiteralRange`-typed, so `AddSuperlativeCondition`
#: itself would never offer them anyway) plus a handful of common numeric
#: ones already in `PREDICATE_LEXICON`'s `clause` entries.
SUPERLATIVE_LEXICON: dict[str, dict[str, str]] = {
    # --- genuinely date-typed (compare_after/compare_before in PREDICATE_LEXICON) ---
    DBO + "releaseDate": {"desc": "were released most recently", "asc": "were released earliest"},
    DBO + "birthDate": {"desc": "are the youngest", "asc": "are the oldest"},
    DBO + "deathDate": {"desc": "died most recently", "asc": "died the longest ago"},
    DBO + "foundingDate": {"desc": "were founded most recently", "asc": "were founded earliest"},
    DBO + "date": {"desc": "occurred most recently", "asc": "occurred earliest"},
    DBO + "foundingYear": {"desc": "were founded in the most recent year", "asc": "were founded in the earliest year"},
    # "stopped being active", not "were active until the earliest" (2026-10-08 finding).
    DBO + "activeYearsEndDate": {"desc": "stopped being active most recently", "asc": "stopped being active earliest"},
    DBO + "activeYearsEndYear": {"desc": "stopped being active in the most recent year", "asc": "stopped being active in the earliest year"},
    DBO + "activeYearsStartYear": {"desc": "became active in the most recent year", "asc": "became active in the earliest year"},
    DBO + "birthYear": {"desc": "were born in the most recent year", "asc": "were born in the earliest year"},
    DBO + "completionDate": {"desc": "were completed most recently", "asc": "were completed earliest"},
    DBO + "dissolutionDate": {"desc": "were dissolved most recently", "asc": "were dissolved earliest"},
    DBO + "eruptionYear": {"desc": "erupted in the most recent year", "asc": "erupted in the earliest year"},
    DBO + "formationYear": {"desc": "were formed in the most recent year", "asc": "were formed in the earliest year"},
    DBO + "openingYear": {"desc": "were opened in the most recent year", "asc": "were opened in the earliest year"},
    DBO + "productionEndYear": {"desc": "ended production in the most recent year", "asc": "ended production in the earliest year"},
    DBO + "productionStartYear": {"desc": "began production in the most recent year", "asc": "began production in the earliest year"},
    DBO + "publicationDate": {"desc": "were published most recently", "asc": "were published earliest"},
    DBP + "admittancedate": {"desc": "were admitted most recently", "asc": "were admitted earliest"},
    DBP + "date": {"desc": "are dated most recently", "asc": "are dated earliest"},
    DBP + "birthDate": {"desc": "are the youngest", "asc": "are the oldest"},
    DBP + "releaseDate": {"desc": "were released most recently", "asc": "were released earliest"},
    # --- common numeric magnitudes (from PREDICATE_LEXICON's "have a X of {obj}" entries) ---
    DBO + "populationTotal": {"desc": "are the most populous", "asc": "are the least populous"},
    DBO + "elevation": {"desc": "are the highest", "asc": "are the lowest"},
    DBO + "areaTotal": {"desc": "are the largest", "asc": "are the smallest"},
    DBO + "height": {"desc": "are the tallest", "asc": "are the shortest"},
    DBO + "capacity": {"desc": "have the largest capacity", "asc": "have the smallest capacity"},
    DBO + "budget": {"desc": "had the largest budget", "asc": "had the smallest budget"},
    DBO + "revenue": {"desc": "had the highest revenue", "asc": "had the lowest revenue"},
    DBO + "netIncome": {"desc": "had the highest net income", "asc": "had the lowest net income"},
    DBO + "mass": {"desc": "are the most massive", "asc": "are the least massive"},
    DBO + "length": {"desc": "are the longest", "asc": "are the shortest"},
    DBO + "weight": {"desc": "are the heaviest", "asc": "are the lightest"},
    DBO + "runtime": {"desc": "have the longest runtime", "asc": "have the shortest runtime"},
    DBO + "meanRadius": {"desc": "are the largest", "asc": "are the smallest"},
    DBO + "maximumDepth": {"desc": "are the deepest", "asc": "are the shallowest"},
    DBO + "seatingCapacity": {"desc": "have the most seats", "asc": "have the fewest seats"},
    DBO + "numberOfEmployees": {"desc": "employ the most people", "asc": "employ the fewest people"},
    # Country indicators (2026-09-27, typed xsd:float in the DBpedia mirror).
    DBO + "humanDevelopmentIndex": {
        "desc": "have the highest Human Development Index",
        "asc": "have the lowest Human Development Index",
    },
    DBO + "giniCoefficient": {
        "desc": "have the highest Gini coefficient",
        "asc": "have the lowest Gini coefficient",
    },
    DBP + "elevationM": {"desc": "are the highest", "asc": "are the lowest"},
    DBP + "capacity": {"desc": "have the largest capacity", "asc": "have the smallest capacity"},
    DBP + "length": {"desc": "are the longest", "asc": "are the shortest"},
    DBP + "employees": {"desc": "employed the most people", "asc": "employed the fewest people"},
    # Complexity-3 stream (2026-10-03), see `PREDICATE_LEXICON`'s block of
    # the same date.
    DBO + "firstAscentYear": {"desc": "were first ascended in the most recent year", "asc": "were first ascended in the earliest year"},
    DBO + "maidenFlight": {"desc": "first flew most recently", "asc": "first flew earliest"},
    DBO + "finalFlight": {"desc": "last flew most recently", "asc": "last flew earliest"},
    DBO + "prominence": {"desc": "are the most prominent", "asc": "are the least prominent"},
    DBO + "diameter": {"desc": "have the largest diameter", "asc": "have the smallest diameter"},
    DBO + "averageDepth": {"desc": "have the greatest average depth", "asc": "have the smallest average depth"},
    DBO + "failedLaunches": {"desc": "had the most failed launches", "asc": "had the fewest failed launches"},
    DBO + "width": {"desc": "are the widest", "asc": "are the narrowest"},
    DBO + "lowerEarthOrbitPayload": {
        "desc": "carry the largest payload to low Earth orbit",
        "asc": "carry the smallest payload to low Earth orbit",
    },
    DBO + "rocketStages": {"desc": "have the most stages", "asc": "have the fewest stages"},
    DBO + "totalLaunches": {"desc": "had the most launches", "asc": "had the fewest launches"},
    DBO + "successfulLaunches": {"desc": "had the most successful launches", "asc": "had the fewest successful launches"},
    DBO + "partialFailedLaunches": {
        "desc": "had the most partially failed launches",
        "asc": "had the fewest partially failed launches",
    },
    DBO + "unknownOutcomes": {
        "desc": "had the most launches with an unknown outcome",
        "asc": "had the fewest launches with an unknown outcome",
    },
    DBO + "numberOfPads": {"desc": "have the most launch pads", "asc": "have the fewest launch pads"},
    DBO + "area": {"desc": "are the largest", "asc": "are the smallest"},
    DBO + "recordDate": {"desc": "were recorded most recently", "asc": "were recorded earliest"},
    DBO + "yearOfConstruction": {"desc": "were built most recently", "asc": "were built earliest"},
    DBO + "numberOfVineyards": {"desc": "have the most vineyards", "asc": "have the fewest vineyards"},
    DBO + "numberOfWineries": {"desc": "have the most wineries", "asc": "have the fewest wineries"},
    DBO + "deathYear": {"desc": "died in the most recent year", "asc": "died in the earliest year"},
    DBO + "openingDate": {"desc": "were opened most recently", "asc": "were opened earliest"},
    DBO + "closingDate": {"desc": "were closed most recently", "asc": "were closed earliest"},
    DBO + "formationDate": {"desc": "were formed most recently", "asc": "were formed earliest"},
    DBO + "dissolutionYear": {"desc": "were dissolved in the most recent year", "asc": "were dissolved in the earliest year"},
    DBO + "areaMetro": {"desc": "have the largest metropolitan area", "asc": "have the smallest metropolitan area"},
    DBO + "percentageOfAreaWater": {
        "desc": "have the largest share of water area",
        "asc": "have the smallest share of water area",
    },
    DBO + "populationDensity": {"desc": "are the most densely populated", "asc": "are the least densely populated"},
    DBO + "areaUrban": {"desc": "have the largest urban area", "asc": "have the smallest urban area"},
    DBO + "populationUrban": {"desc": "have the largest urban population", "asc": "have the smallest urban population"},
}

#: Curated (2026-09-21 finding: "Which novelists who won the Nobel
#: Prize in Literature are the oldest?" should read "novelist"/"is" --
#: `LIMIT 1` means exactly one row) map from a clause's own leading word to
#: its singular ("it") form, covering every distinct leading word actually
#: used across `PREDICATE_LEXICON`'s `clause`/`neg_clause`/`compare_after`/
#: `compare_before` values and `SUPERLATIVE_LEXICON`'s `asc`/`desc` values
#: (checked by scanning this module's own two lexicon tables, 2026-09-21).
#: English has exactly two ways a leading verb needs to change here: the
#: three irregular present-tense forms (`are`/`were`/`have` -- plus `do`,
#: which only ever appears as the auxiliary in "do not {verb}") flip to
#: `is`/`was`/`has`/`does`; every other *present*-tense verb takes a
#: mechanical "+s" ("produce" -> "produces"). A *past*-tense leading verb
#: ("won", "were released" -- already covered by `were` above, "died",
#: "occurred", ...) needs no change at all, since English past tense
#: doesn't mark number ("they won" / "it won") -- those map to themselves
#: rather than being left out, so a dict lookup miss
#: (`_singularize_verb_phrase`) can be told apart from "checked, and this
#: one genuinely doesn't change". Grows the same one-reviewed-entry-at-a-
#: time way as every other table in this module, by re-running the same
#: leading-word scan whenever a new template is added to either lexicon.
_SINGULAR_VERB_OVERRIDES: dict[str, str] = {
    "are": "is",
    "were": "was",
    "have": "has",
    "do": "does",
    "belong": "belongs",
    "border": "borders",
    "consist": "consists",
    "contain": "contains",
    "cross": "crosses",
    "employ": "employs",
    "end": "ends",
    "feature": "features",
    "follow": "follows",
    "grow": "grows",
    "include": "includes",
    "originate": "originates",
    "play": "plays",
    "practice": "practices",
    "produce": "produces",
    "redirect": "redirects",
    "reside": "resides",
    "star": "stars",
    "start": "starts",
    "use": "uses",
    "weigh": "weighs",
    "work": "works",  # `dbo:field`, "work in the field of" (2026-10-08)
    "attended": "attended",
    "became": "became",
    "began": "began",
    "died": "died",
    "stopped": "stopped",  # `activeYearsEnd*` superlatives (2026-10-08)
    "studied": "studied",  # `dbo:education` (2026-11-07)
    "commanded": "commanded",  # `_INVERSE_CLAUSES` (2026-10-08)
    "involved": "involved",
    "starred": "starred",
    "did": "did",
    "employed": "employed",
    "ended": "ended",
    "erupted": "erupted",
    "had": "had",
    "held": "held",
    "influenced": "influenced",
    "occurred": "occurred",
    "played": "played",
    "resulted": "resulted",
    "started": "started",
    "won": "won",
    "carry": "carries",
    "come": "comes",
    # Adverbs before a past-tense verb ("first flew", "last flew"): no change.
    "first": "first",
    "last": "last",
}


#: A second, distinct singular-number fix (2026-09-21, found by regenerating
#: the benchmark right after the leading-verb fix above -- the same "read
#: the real output" discipline the `is_human` bug was caught with): a
#: template like `dbo:party`'s "are members of {obj}" doesn't just need its
#: copula conjugated -- the role noun right after it ("members") agrees
#: with the *subject's* count too, completely independently of the copula,
#: and unlike an ordinary object it isn't the `{obj}` placeholder at all, so
#: `_render_label`/pluralization never touches it. "is members of {obj}" is
#: exactly as wrong as "are members of {obj}" for a singular subject -- the
#: correct singular is "is *a* member of {obj}" (copula, indefinite article,
#: singular noun, all three not one). Checked every `clause`/`neg_clause`/
#: `compare_after`/`compare_before` template in this module for this exact
#: "(are|were)(-not)? <plural role noun>" shape (2026-09-21 audit, the same
#: scan that produced `_SINGULAR_VERB_OVERRIDES`): `member`/`part`/
#: `subsidiary`/`satellite` (from `dbo:party`/`dbp:party`/`dbo:parent`-
#: adjacent "X are parts/subsidiaries/satellites of {obj}" templates) plus
#: `governor`/`successor` (from `dbp:governor`/`dbp:successor`'s
#: `compare_after`/`compare_before` -- noted elsewhere in this module as
#: date-typed mislabels `AddSuperlativeCondition` itself never offers, but
#: still reachable here if a *different* predicate in the same query is the
#: one being superlative-sorted).
_ROLE_NOUN_SINGULAR: dict[str, str] = {
    "members": "a member",
    "parts": "a part",
    "subsidiaries": "a subsidiary",
    "satellites": "a satellite",
    "governors": "a governor",
    "successors": "a successor",
    "children": "a child",  # `dbo:parent`'s "are children of" (2026-10-03)
    "citizens": "a citizen",  # `dbo:nationality`'s "are citizens of" (2026-10-03)
}

_ROLE_NOUN_RE = re.compile(
    r"^(are|were)( not)? (" + "|".join(_ROLE_NOUN_SINGULAR) + r")\b"
)


def _singularize_verb_phrase(phrase: str) -> str:
    """`phrase` conjugated for a singular subject instead of the plural
    every `clause`/`neg_clause`/`compare_after`/`compare_before`/superlative
    template is written for by default -- "are located in" -> "is located
    in", "do not star {obj}" -> "does not star {obj}" (only the auxiliary
    changes; the bare infinitive "star" after "not" is untouched, unlike the
    plain "star {obj}" clause on its own -> "stars {obj}"), "won" -> "won"
    (English past tense doesn't mark number), "are members of {obj}" -> "is
    a member of {obj}" (`_ROLE_NOUN_RE`, checked first since it spans more
    than just the leading word). Only ever called when
    `_order_by_superlative` has confirmed the query returns exactly one row
    (see `_build_question`) -- leaves `phrase` unchanged on a lookup miss in
    either table: a new template landing here uncatalogued should read as
    still slightly off and get caught the same way the `is_human` bug was
    -- by regenerating and reading the real benchmark -- rather than
    silently guess at a conjugation with no signal that it might be
    wrong."""

    role_match = _ROLE_NOUN_RE.match(phrase)
    if role_match is not None:
        copula, neg, noun = role_match.groups()
        singular_copula = "is" if copula == "are" else "was"
        return f"{singular_copula}{neg or ''} {_ROLE_NOUN_SINGULAR[noun]}" + phrase[role_match.end() :]

    first, sep, rest = phrase.partition(" ")
    return _SINGULAR_VERB_OVERRIDES.get(first, first) + sep + rest


def _singularize_wh_noun(wh: str) -> str:
    """The WH head noun conjugated for a singular referent -- "Which
    novelists" -> "Which novelist", "What hovercraft companies" -> "What
    hovercraft company" -- via `inflect.singular_noun` on the head phrase's
    own last word, the same "head noun is the phrase's last word" shape
    `_naive_plural` already relies on `inflect` for, in reverse. Leaves `wh`
    unchanged when there's no noun to conjugate at all: a bare "Who" reads
    the same for one person or many ("Who is the oldest?"), so it never
    starts with "What "/"Which " and falls through untouched."""

    for prefix in ("What ", "Which "):
        if wh.startswith(prefix):
            words = wh[len(prefix) :].split(" ")
            singular_last = _inflect.singular_noun(words[-1]) or words[-1]
            return prefix + " ".join(words[:-1] + [singular_last])
    return wh


#: Curated (2026-09-20, "polish the textual form" request) subset of
#: `PREDICATE_LEXICON`'s locative predicates whose `clause`/`neg_clause`
#: template is fundamentally a copula plus a prepositional phrase ("are
#: located in {obj}") -- for exactly these, the PP alone still reads as a
#: natural attributive modifier once the copula is dropped ("in {obj}"),
#: so `_pull_adverbial` can fold the whole conjunct directly onto the WH
#: head noun (`_say_wh_adv`) instead of chaining a
#: whole separate finite clause with "and"/"but". Deliberately narrow and
#: hand-picked, not derived by pattern-matching every `PREDICATE_LEXICON`
#: entry that happens to end in "in {obj}": several of those (e.g.
#: `dbo:programmingLanguage`'s "are written in {obj}",
#: `dbo:spokenIn`'s "are spoken in {obj}") would read misleadingly, or
#: outright wrong, as a bare locative PP -- the same "an LLM/heuristic
#: draft is reviewed, never merged unread" discipline the rest of this
#: lexicon follows. Grows the same way `PREDICATE_LEXICON` does: one
#: reviewed entry per predicate actually found to compress this cleanly,
#: not attempted exhaustively up front.
ADVERBIAL_LEXICON: dict[str, dict[str, str]] = {
    DBO + "locationCountry": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "country": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "location": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "locatedInArea": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "headquarter": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "birthPlace": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "deathPlace": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBO + "city": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBP + "city": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBP + "country": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
    DBP + "locationCountry": {"adverbial": "in {obj}", "neg_adverbial": "outside {obj}"},
}

#: Curated (2026-09-20, "polish the textual form" request, the "complement"
#: half) predicates whose object, when it denotes a generic class/kind
#: rather than a named individual (`_class_entity_plural`), reads more
#: naturally folded directly into the WH head noun as an attributive
#: compound ("What *hovercraft* companies ...?") than as a separate base
#: clause ("What companies ... produce hovercrafts"). `_pull_compound_head`
#: only ever tries this for a predicate listed here. Narrower even than
#: `ADVERBIAL_LEXICON`: unlike a locative PP, a bare noun compound only
#: reads naturally for a "kind of thing this entity produces/is made of/is
#: an instance of" relation -- most class-object predicates don't compound
#: this way at all (e.g. `dbo:award`'s "Nobel Prize" doesn't turn "people"
#: into "Nobel Prize people"). Started with the one real, tested case this
#: project already has (`dbo:product`, the hovercraft-companies example);
#: grows only as a new case is actually found to compound cleanly, the same
#: one-reviewed-entry-at-a-time discipline as every other table here.
COMPOUND_HEAD_PREDICATES: frozenset[str] = frozenset({DBO + "product"})

#: Curated (2026-09-21 finding on the regenerated benchmark) predicates
#: whose class-denoting object (`_class_entity_plural`) always denotes a
#: *subclass of person* -- not just an attribute of the entity, but a more
#: specific class the entity is itself a member of. For exactly these, when
#: the WH head noun already denotes a person (`Who`, `_wh_head`), the whole
#: clause can be folded into a *replacement* head noun ("novelists" instead
#: of "people") rather than surviving as a separate clause or relative
#: clause -- "Which novelists won the Nobel Prize in Literature?" instead of
#: "Which people that won the Nobel Prize in Literature are novelists?".
#: Unlike `COMPOUND_HEAD_PREDICATES` (an attributive modifier stacked *onto*
#: an existing head, "hovercraft companies"), this is subsumption: the
#: object class *replaces* the generic "people" head outright, which only
#: reads correctly for a predicate that means "is a member of this class of
#: people" (occupation/profession) -- never an arbitrary attribute of a
#: person ("award people" or "birthplace people" would be wrong the same way
#: "novelist people" is). Checked against every predicate actually used in
#: this project's own KG mirror (`kg_provider/data/dbpedia/dbpedia.ttl`) whose object
#: could plausibly denote a class of people (`occupation`/`profession`/
#: `type`/`class`/`role`/`genre`-named ones): `dbo:occupation` is the only
#: one actually used this way there -- `dbo:type` also occurs, but only ever
#: on non-person entities (companies, cities, universities) in this data, so
#: it's deliberately left out; `dbp:occupation`/`dbo:profession` don't occur
#: at all. Grows the same one-reviewed-entry-at-a-time way as every other
#: table here, not by guessing every predicate that might plausibly qualify.
PERSON_CLASS_PREDICATES: frozenset[str] = frozenset({DBO + "occupation"})

#: `plain="other"` (2026-11-06, uniform-1 v3): a MINUS-excluded predicate read
#: as "has a value, and not this one" ("have an occupation other than
#: composer"), which says the open-world gold's `?x P ?v` in words; the
#: object label singular.
OTHER_CLAUSE: dict[str, str] = {
    DBO + "occupation": "have an occupation other than {obj}",
    "http://dbpedia.org/property/occupation": "have an occupation other than {obj}",
    DBO + "profession": "have a profession other than {obj}",
    DBO + "nationality": "are citizens of a country other than {obj}",
    DBO + "stateOfOrigin": "come from a place other than {obj}",
    DBO + "country": "are located in a country other than {obj}",
    "http://dbpedia.org/property/country": "are located in a country other than {obj}",
    DBO + "field": "work in a field other than {obj}",
}

#: The noun of a MINUS-excluded predicate, with its article, for the
#: "listed" wordings (2026-11-06, uniform-1 reading test): they say both
#: triples of the open-world elsewhere gold, `?x P ?v` ("have at least one
#: occupation listed") and the MINUS ("none of which is composer" / "are not
#: listed with the occupation composer"), in terms of what DBpedia lists.
NEG_NOUNS: dict[str, str] = {
    DBO + "occupation": "an occupation",
    "http://dbpedia.org/property/occupation": "an occupation",
    DBO + "profession": "a profession",
    DBO + "nationality": "a nationality",
    DBO + "stateOfOrigin": "a state of origin",
    DBO + "country": "a country",
    "http://dbpedia.org/property/country": "a country",
    DBO + "field": "a field",
    # places that are not countries (2026-11-07, classes-1: PlaceCondition anchored at dbo:Place;
    # the LocationCondition kind)
    DBO + "birthPlace": "a birthplace",
    DBO + "deathPlace": "a place of death",
    DBO + "residence": "a residence",
    DBO + "restingPlace": "a resting place",
    DBO + "hometown": "a hometown",
}

#: `plain=<style>`: the negative-conjunct template per MINUS-excluded predicate.
NEG_STYLES: dict[str, dict[str, str]] = {
    "other": OTHER_CLAUSE,
    "listed-a": {p: f"have at least one {n.split(' ', 1)[1]} listed, none of which is {{obj}}" for p, n in NEG_NOUNS.items()}
    # country (2026-11-07: "have at least one country listed" too bulky and unnatural)
    | {p: "are associated with at least one country, none of which is {obj}"
       for p in (DBO + "country", "http://dbpedia.org/property/country")},
    "listed-b": {p: f"have {n} listed, and are not listed with the {n.split(' ', 1)[1]} {{obj}}"
                 for p, n in NEG_NOUNS.items()},
}

#: Plural noun for a WH-head class, e.g. "What books ...?". A subclass of
#: `PERSON_CLASS` with no entry here reads as "Who" (see `_wh_head`).
CLASS_LEXICON: dict[str, str] = {
    DBO + "Book": "books",
    DBO + "Company": "companies",
    # Entries below (2026-09-19): drafted by gemma4:26b (same
    # tournament-selected model as PREDICATE_LEXICON's QALD-9-plus batch
    # above) for the classes QALD-9-plus's own questions use most, reviewed
    # by hand -- all read correctly as-is, no fixes needed (unlike the
    # predicate batch, a plural noun has no relation "direction" to get
    # backwards). `dbo:Person` itself is deliberately excluded: with no entry
    # it reads as "Who" (`_wh_head`), which is what a bare person query wants.
    DBO + "Film": "movies",
    DBO + "Country": "countries",
    DBO + "City": "cities",
    DBO + "Mountain": "mountains",
    DBO + "Actor": "actors",
    DBO + "Airline": "airlines",
    DBO + "Astronaut": "astronauts",
    DBO + "BasketballPlayer": "basketball players",
    DBO + "Cave": "caves",
    DBO + "Lake": "lakes",
    DBO + "River": "rivers",
    DBO + "Album": "albums",
    DBO + "Bridge": "bridges",
    DBO + "Holiday": "holidays",
    DBO + "Museum": "museums",
    DBO + "Organisation": "organisations",
    DBO + "ProgrammingLanguage": "programming languages",
    DBO + "SoccerClub": "soccer clubs",
    DBO + "TelevisionShow": "television shows",
    DBO + "Volcano": "volcanoes",
    DBO + "Writer": "writers",
    DBO + "Animal": "animals",
    DBO + "ArtificialSatellite": "artificial satellites",
    DBO + "Brewery": "breweries",
    DBO + "Building": "buildings",
    DBO + "Library": "libraries",
    DBO + "Musical": "musicals",
    DBO + "PoliticalParty": "political parties",
    DBO + "Politician": "politicians",
    # QALD-9-plus batch (2026-09-19): generated with gemma4:26b, cross-checked
    # against qwen3.8:latest/qwen3.8-flash-next/llama4:16x17b on a sample (no
    # errors found for classes -- a plural noun has no relation direction to
    # get backwards, unlike predicates).
    DBO + "AdministrativeRegion": "administrative regions",
    DBO + "Airport": "airports",
    DBO + "Alliance": "alliances",
    DBO + "Artist": "artists",
    DBO + "Automobile": "automobiles",
    DBO + "Band": "bands",
    DBO + "Beverage": "beverages",
    DBO + "Bird": "birds",
    DBO + "BodyOfWater": "bodies of water",
    DBO + "ChessPlayer": "chess players",
    DBO + "DartsPlayer": "darts players",
    DBO + "FormulaOneRacer": "formula one racers",
    DBO + "Island": "islands",
    DBO + "Language": "languages",
    DBO + "LaunchPad": "launch pads",
    DBO + "MilitaryConflict": "military conflicts",
    DBO + "Monarch": "monarchs",
    DBO + "Person": "people",
    DBO + "Place": "places",
    DBO + "Pope": "popes",
    DBO + "President": "presidents",
    DBO + "Protein": "proteins",
    DBO + "RecordLabel": "record labels",
    DBO + "Rocket": "rockets",
    DBO + "Royalty": "royalties",
    DBO + "Satellite": "satellites",
    DBO + "Scientist": "scientists",
    DBO + "Settlement": "settlements",
    DBO + "Ship": "ships",
    DBO + "SoccerPlayer": "soccer players",
    DBO + "Software": "software programs",
    DBO + "Song": "songs",
    DBO + "Sport": "sports",
    DBO + "Stadium": "stadiums",
    DBO + "Swimmer": "swimmers",
    DBO + "Town": "towns",
    DBO + "University": "universities",
    DBO + "VideoGame": "video games",
    DBO + "Weapon": "weapons",
    DBO + "WorldHeritageSite": "world heritage sites",
    # Complexity-3 stream (2026-10-03): answer classes its `AnswerType`
    # mutants were dropped for.
    DBO + "Road": "roads",
    DBO + "Location": "locations",
    DBO + "Dam": "dams",
    DBO + "Glacier": "glaciers",
    DBO + "MilitaryUnit": "military units",
    DBO + "Single": "singles",
    DBO + "NaturalRegion": "natural regions",
    DBO + "Wine": "wines",
    DBO + "WineRegion": "wine regions",
    DBO + "Hotel": "hotels",
    DBO + "Award": "awards",
    DBO + "HistoricalPeriod": "historical periods",
    DBO + "FictionalCharacter": "fictional characters",
    DBO + "SoapCharacter": "soap opera characters",
}

PERSON_CLASS = ast.IRI(kind="full", text=DBO + "Person")

DBR = "http://dbpedia.org/resource/"

#: Entities that denote a generic class of things (e.g. `dbr:Hovercraft`,
#: the vehicle type a `dbo:product` triple points to) rather than one named
#: individual, but that the KG itself gives no structural signal for --
#: `SchemaProvider.is_class`'s real, data-driven check (does anything use
#: `entity` as an `rdf:type`, or is it asserted `owl:Class`/`rdfs:Class`?)
#: correctly handles a well-modeled KG, but live DBpedia carries *no* such
#: signal for `dbr:Hovercraft` at all (checked against the real endpoint,
#: 2026-09-19: no `owl:Class`/`rdfs:Class` triple, nothing typed via it, and
#: `dbo:Hovercraft` -- the *ontology* class, a different IRI -- doesn't
#: exist either). A real, known DBpedia modeling gap, not a bug in the
#: check: some DBpedia resources double as generic-topic references with no
#: way to tell them apart from a named individual structurally. Curated by
#: hand here, the same way `PREDICATE_LEXICON`/`CLASS_LEXICON` already are,
#: as the fallback for exactly this gap.
#:
#: Maps to an explicit plural rather than just recording membership (a plain
#: `set[str]` until 2026-09-19): `_naive_plural` blindly appends a suffix, so
#: it mangles a label that's already plural (e.g. "Presidents of the United
#: States" -> "presidents of the united stateses") -- exactly what a batch
#: of QALD-9-plus entities surfaced once curated at scale. Reviewed plurals
#: are stored directly rather than left to that heuristic at render time.
KNOWN_CLASS_ENTITIES: dict[str, str] = {
    DBR + "Hovercraft": "hovercrafts",
    # Same gap, found by scripts/generate_lexicon.py against QALD-9-plus's
    # own entities (2026-09-19): dbr:Surfer" (a profession, e.g. as a
    # dbo:occupation value) has no owl:Class/rdfs:Class assertion and
    # nothing is typed via it either.
    DBR + "Surfer": "surfers",
    # Same gap, same predicate (2026-09-20 finding on the regenerated
    # benchmark): the real `dbo:occupation` values this project's own KG
    # mirror crawl actually landed on (`kg_provider/data/dbpedia/dbpedia.ttl`) -- each
    # `a dbo:Profession` in the mirror, never asserted `owl:Class`/
    # `rdfs:Class`, and nothing is typed via any of them either (verified
    # against the mirror directly, same check as `is_class` itself runs).
    DBR + "Novelist": "novelists",
    DBR + "Playwright": "playwrights",
    DBR + "Journalist": "journalists",
    DBR + "Short_story_writer": "short story writers",
    # Same gap, found while auditing every `dbo:occupation` value actually
    # used in this project's own KG mirror for the new `PERSON_CLASS_PREDICATES`
    # head-folding feature (2026-09-21): `dbr:Screenwriter` (used by
    # Naguib Mahfouz) has no `a dbo:Profession` assertion at all, and
    # `dbr:War_correspondent` (used by John Steinbeck) has one but, like
    # every entry in this table, still no `owl:Class`/`rdfs:Class` assertion
    # -- neither was curated before now because nothing had exercised
    # `_class_entity_plural` on them specifically.
    DBR + "Screenwriter": "screenwriters",
    DBR + "War_correspondent": "war correspondents",
    # QALD-9-plus batch (2026-09-19): entities gemma4:26b judged to denote a
    # generic kind rather than one named individual (same DBpedia modeling gap
    # as dbr:Hovercraft/dbr:Surfer above) -- reviewed by hand; 6 candidates from
    # the same batch were dropped (a mismatched/missing rdfs:label, or a
    # single-letter resource too ambiguous to trust), see common/docs/JOURNAL.md.
    DBR + "Actor": "actors",
    DBR + "Advertising": "advertisements",
    DBR + "Aerospace": "aerospaces",
    DBR + "Amphibian": "amphibians",
    DBR + "Autobiography": "autobiographies",
    DBR + "Baguette": "baguettes",
    DBR + "Bandleader": "bandleaders",
    DBR + "Beer": "beers",
    DBR + "Beer_in_Ireland": "beers in ireland",
    DBR + "Capital_city": "capital cities",
    DBR + "Carrot_cake": "carrot cakes",
    DBR + "Category:Action_role-playing_video_games": "action role-playing video games",
    DBR + "Category:Assassins_of_Julius_Caesar": "assassins of julius caesar",
    DBR + "Category:Castles_in_the_United_States": "castles",
    DBR + "Category:Chemical_elements": "chemical elements",
    DBR + "Category:Cities_in_Germany": "cities",
    DBR + "Category:Companies_based_in_North_Rhine-Westphalia": "companies",
    DBR + "Category:Countries_in_Africa": "countries",
    DBR + "Category:Countries_in_Europe": "countries",
    DBR + "Category:Critically_endangered_animals": "animals",
    DBR + "Category:Exploration_ships": "exploration ships",
    DBR + "Category:James_Bond_films": "films",
    DBR + "Category:Mars_rovers": "mars rovers",
    DBR + "Category:Missions_to_the_Sun": "missions to the sun",
    DBR + "Category:Presidents_of_the_United_States": "presidents",
    DBR + "Category:Prohibition-era_gangsters": "gangsters",
    DBR + "Category:States_of_the_United_States": "states",
    DBR + "Chancellor_of_Germany": "chancellors of germany",
    DBR + "Chemist": "chemists",
    DBR + "Chocolate_chip_cookie": "chocolate chip cookies",
    DBR + "Cocoa_bean": "cocoa beans",
    DBR + "Cola": "colas",
    DBR + "Computer_science": "computer sciences",
    DBR + "Constitutional_monarchy": "constitutional monarchies",
    DBR + "Electronics": "electronics",
    DBR + "Elephant": "elephants",
    DBR + "Emperor_of_China": "emperors of china",
    DBR + "English_Gothic_architecture": "early english periods",
    DBR + "Flash_flood": "flash floods",
    DBR + "Gangster": "gangsters",
    DBR + "German_Shepherd": "german shepherds",
    DBR + "Grunge": "grunge",
    DBR + "Horse_racing": "horse races",
    DBR + "Hylidae": "hylids",
    DBR + "Indigo": "indigos",
    DBR + "Japanese_language": "japanese languages",
    DBR + "King_of_Rome": "kings of rome",
    DBR + "Melon_de_Bourgogne": "melon de bourogne",
    DBR + "Metalcore": "metalcores",
    DBR + "Millipede": "millipedes",
    DBR + "Musician": "musicians",
    DBR + "Nonprofit_organization": "nonprofit organizations",
    DBR + "Oceanography": "oceanographies",
    DBR + "Oregon_wine": "oregon wines",
    DBR + "Peanut_butter": "peanut butters",
    DBR + "Persian_language": "persian languages",
    DBR + "Poet": "poets",
    DBR + "Politician": "politicians",
    DBR + "President_of_Montenegro": "presidents of montenegro",
    DBR + "President_of_Pakistan": "presidents of pakistan",
    DBR + "Prime_Minister_of_Spain": "prime ministers of spain",
    DBR + "Pro-Europeanism": "pro-europeanisms",
    DBR + "Proinsulin": "proinsulins",
    DBR + "Rapid_transit": "rapid transit systems",
    DBR + "Skateboarder": "skateboarders",
    DBR + "Sparkling_wine": "sparkling wines",
    DBR + "Taiko": "taikos",
    DBR + "Trumpet": "trumpets",
    DBR + "Uzi": "uzis",
}


#: Predicates whose clause names its object in the singular ("have the
#: profession {obj}"): never pluralized as a class entity -- "have the
#: profession politicians" for dbr:Politician (2026-11-07, classes-1).
SINGULAR_OBJECT_PREDICATES: frozenset[str] = frozenset({DBO + "profession"})


def _class_entity_plural(
    entity: ast.IRI, schema: SchemaProvider, prologue: ast.Prologue, raw_label: str, pred_full: str | None = None
) -> str | None:
    """The plural to render `entity` as if it denotes a class, else `None`
    (a named individual, or a literal). Checks the curated
    `KNOWN_CLASS_ENTITIES` override first (a real DBpedia modeling gap, see
    its own comment); falls back to the real, data-driven `is_class` check
    plus the naive heuristic only for a class-denoting entity that hasn't
    been curated yet.

    The object of a `PERSON_CLASS_PREDICATES` predicate (`pred_full`) is a
    kind of person by the predicate's own meaning, curated or not:
    `dbr:Film_director` and `dbr:Actress` rendered as "are Film director",
    "are Actress" (2026-10-03, manual check of `dbo:occupation`)."""

    full = resolve_iri(entity, prologue)
    if pred_full in SINGULAR_OBJECT_PREDICATES:
        return None
    if full in KNOWN_CLASS_ENTITIES:
        return KNOWN_CLASS_ENTITIES[full]
    if pred_full in PERSON_CLASS_PREDICATES:
        return _naive_plural(raw_label)
    if schema.is_class(entity):
        return _naive_plural(raw_label)
    return None


_inflect = inflect.engine()


def _naive_plural(word: str) -> str:
    """English pluralization for a class-denoting entity's label, via the
    `inflect` library -- real morphology (irregulars like "child" ->
    "children", invariants like "hovercraft"/"series", and the head noun in
    a multi-word phrase like "President of the United States" -> "Presidents
    of the United States"), not the hand-rolled suffix-only heuristic this
    replaced (2026-09-19): that one always added a suffix regardless, so it
    got every one of those cases wrong."""

    return _inflect.plural(word.lower())


#: Curated per-entity override (2026-09-21 finding: "Which novelists
#: who won Nobel Prize in Literature?" should read "...won *the* Nobel Prize
#: in Literature") for named individuals whose English article usage is
#: about that *specific* name, not a general category -- "the United
#: States"/"the United Kingdom" are conventional fixed forms, unlike
#: ordinary country names ("Russia", "Australia": zero article). Checked
#: against every place name actually used as a filter value in this
#: project's own KG mirror (`kg_provider/data/dbpedia/dbpedia.ttl`); grows the same
#: one-reviewed-entry-at-a-time way as every other table here. Checked
#: before `_DEFINITE_ARTICLE_SUFFIXES` below since it can go either way: an
#: entity in here might otherwise match (or fail to match) that general
#: heuristic for reasons that don't apply to it specifically.
DEFINITE_ARTICLE_OVERRIDES: dict[str, bool] = {
    DBR + "United_States": True,
    DBR + "United_Kingdom": True,
    DBR + "Matterhorn": True,  # "Who first ascended the Matterhorn?" (2026-10-03)
    DBR + "Ottoman_Empire": True,  # "Who is a citizen of the Ottoman Empire?" (2026-10-03)
}

#: General-English fallback for `_needs_definite_article`: a closed,
#: hand-picked set of trailing head-noun words that reliably take "the" in a
#: proper name *regardless of the specific name* -- "the Nobel Prize in
#: Literature", "the Democratic Party", "the North Sea", "the Panama Canal",
#: "the European Union" -- unlike `DEFINITE_ARTICLE_OVERRIDES` above, this is
#: a linguistic fact about the category, not a per-entity curation, so it is
#: allowed to include well-established categories this project's own data
#: hasn't happened to exercise yet (ocean/sea/river/canal/strait/gulf/union),
#: the same way `_naive_plural` leans on general morphology rather than only
#: data-observed cases. Deliberately excludes categories that are genuinely
#: inconsistent in real English regardless of head word -- e.g. "Republic"
#: ("Czech Republic" vs "the Dominican Republic") or "Kingdom" ("the United
#: Kingdom" is really about "United", not "Kingdom": "Spain" is a kingdom too
#: and takes no article) -- rather than guessing a rule that would misfire.
_DEFINITE_ARTICLE_SUFFIXES: frozenset[str] = frozenset(
    {"prize", "party", "union", "ocean", "sea", "canal", "river", "strait", "gulf"}
)

#: Strips a trailing DBpedia disambiguator ("Democratic Party (United
#: States)" -> "Democratic Party") and splits off a trailing prepositional
#: postmodifier ("Nobel Prize in Literature" -> "Nobel Prize"/"Literature",
#: "President of the United States" -> "President"/"the United States") so
#: `_needs_definite_article` can check the label's own head noun instead of
#: whatever word happens to come last -- the same "head noun first, modifier
#: after" shape `_naive_plural`'s docstring already relies on `inflect` to
#: handle for pluralization.
_ARTICLE_DISAMBIGUATOR_RE = re.compile(r"\s*\([^)]*\)\s*$")
_ARTICLE_POSTMODIFIER_RE = re.compile(r"\s+(?:of|in|for|on)\s+", re.IGNORECASE)


def _head_word(raw_label: str) -> str:
    """The lowercase last word of `raw_label`'s own head noun phrase, e.g.
    "prize" for "Nobel Prize in Literature" or "party" for "Democratic Party
    (United States)" -- see `_ARTICLE_DISAMBIGUATOR_RE`/
    `_ARTICLE_POSTMODIFIER_RE` above for why a plain "last word of the whole
    label" would get both of those wrong."""

    without_disambiguator = _ARTICLE_DISAMBIGUATOR_RE.sub("", raw_label)
    head_phrase = _ARTICLE_POSTMODIFIER_RE.split(without_disambiguator, maxsplit=1)[0]
    words = head_phrase.split()
    return words[-1].rstrip(".,").lower() if words else ""


def _needs_definite_article(entity: ast.IRI, prologue: ast.Prologue, raw_label: str) -> bool:
    """Whether `raw_label` should be prefixed with "the" when `entity`
    appears as a named individual in a generated question ("the Nobel Prize
    in Literature", "the United States") -- checks the curated per-entity
    `DEFINITE_ARTICLE_OVERRIDES` first, then falls back to the general
    `_DEFINITE_ARTICLE_SUFFIXES` heuristic on the label's own head word (see
    each table's own comment for why the split exists). Never called for a
    class-denoting entity: `_render_label` already turns those into a bare
    plural common noun before this would run, and "the novelists" would be
    wrong there the same way "a novelists" would be."""

    full = resolve_iri(entity, prologue)
    if full in DEFINITE_ARTICLE_OVERRIDES:
        return DEFINITE_ARTICLE_OVERRIDES[full]
    return _head_word(raw_label) in _DEFINITE_ARTICLE_SUFFIXES


#: "the X of Y" (`DescribeEntityViaRelation`, D2, 2026-11-12, the harder-mutations step): the noun for a
#: functional relation `Y q E`, so that `?uri p ?e . Y q ?e` reads "... p the {noun} of Y" ("people born in the
#: capital of Ghana"). Only relations listed here are phrased (and offered by the stream): one value per subject,
#: one plain reading.
RELATION_NOUN_LEXICON: dict[str, str] = {
    DBO + "capital": "capital",
    DBO + "largestCity": "largest city",
    DBO + "birthPlace": "birthplace",
    DBO + "deathPlace": "place of death",
    DBO + "hometown": "hometown",
    DBO + "residence": "residence",
    DBO + "headquarter": "headquarters",
    DBO + "party": "party",
    DBO + "religion": "religion",
    DBO + "recordLabel": "record label",
    DBO + "genre": "genre",
    DBO + "team": "team",
    DBO + "league": "league",
    DBO + "movement": "movement",
    DBO + "field": "field",
    DBO + "country": "country",
    DBO + "city": "city",
    DBO + "location": "location",
    DBO + "leader": "leader",
    DBO + "founder": "founder",
    DBO + "successor": "successor",
}


class RelationDescription:
    """A conjunct's object written as "the {noun} of {of}" (D2): `of` is the constant `Y` of `Y q ?e`."""

    def __init__(self, noun: str, of: ast.IRI):
        self.noun, self.of = noun, of


def _relation_hops(query: ast.Query, group: ast.GroupGraphPattern) -> dict[str, RelationDescription]:
    """Variable name -> its description, for every `Y q ?e` in `group` with `q` in `RELATION_NOUN_LEXICON` (the
    hop `DescribeEntityViaRelation` adds): `Y` a constant, or a variable described in turn (D2 twice, "the
    capital of the country where Kofi Annan died")."""
    raw: dict[str, tuple[str, ast.Term]] = {}
    for elt in group.elements:
        if not isinstance(elt, ast.TriplesBlock):
            continue
        for tss in elt.triples:
            if not isinstance(tss.subject, (ast.IRI, ast.Var)):
                continue
            for vo in tss.property_list:
                if isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1 and isinstance(vo.objects[0], ast.Var):
                    noun = RELATION_NOUN_LEXICON.get(resolve_iri(vo.verb.iri, query.prologue))
                    if noun is not None:
                        raw[vo.objects[0].name] = (noun, tss.subject)
    out: dict[str, RelationDescription] = {}

    def resolve(name: str, depth: int = 0) -> "RelationDescription | None":
        if name in out:
            return out[name]
        if name not in raw or depth > 3:
            return None
        noun, of = raw[name]
        if isinstance(of, ast.Var):
            inner = resolve(of.name, depth + 1)
            if inner is None:
                return None
            of = inner
        out[name] = RelationDescription(noun, of)
        return out[name]
    for name in raw:
        resolve(name)
    return out


#: "at least two values" (`AddMultiValueCondition`, 2026-11-12): `?x P ?m1 . ?x P ?m2 . FILTER(?m1 != ?m2)`,
#: a clause with no object of its own (rendered `_say_extra_bare`), plural like every plain conjunct.
MULTI_VALUE_LEXICON: dict[str, str] = {
    DBO + "occupation": "have at least two occupations listed",
    DBO + "award": "have received at least two awards",
    DBO + "nationality": "have at least two nationalities listed",
    DBO + "team": "have played for at least two teams",
    DBO + "genre": "have at least two genres listed",
    DBO + "instrument": "play at least two instruments",
    DBO + "spouse": "have had at least two spouses",
    DBO + "child": "have at least two children listed",
    DBO + "party": "have been members of at least two parties",
    DBO + "education": "have at least two places of education listed",
}

#: `plain="nokg"` (2026-11-21: no question mentions the KG): MULTI_VALUE_LEXICON without "listed". The style
#: is otherwise `plain=True` (negations by `neg_clause`: "were not born in X"; an unknown value is excluded from both
#: "born in X" and "not born in X", the chosen reading, so this matches the open-world MINUS gold).
MULTI_VALUE_LEXICON_NOKG: dict[str, str] = MULTI_VALUE_LEXICON | {
    DBO + "occupation": "have at least two occupations",
    DBO + "nationality": "have at least two nationalities",
    DBO + "genre": "work in at least two genres",
    DBO + "child": "have at least two children",
    DBO + "education": "have at least two places of education",
}


#: D1 (`ResolveEntityViaNestedQuery`, 2026-11-12): the value a base predicate takes, named as a kind for "the
#: {head} that ... and ..." ("people who were born in the place that is located in Ghana and is the capital of
#: the Greater Accra Region"). Only these base predicates are phrased.
SUBQUERY_HEAD_LEXICON: dict[str, str] = {
    DBO + "birthPlace": "place", DBO + "deathPlace": "place", DBO + "residence": "place",
    DBO + "hometown": "place", DBO + "location": "place", DBO + "nationality": "country",
    DBO + "party": "party", DBO + "award": "award", DBO + "genre": "genre", DBO + "team": "team",
    DBO + "education": "institution", DBO + "instrument": "instrument", DBO + "religion": "religion",
    DBO + "league": "league", DBO + "recordLabel": "record label", DBO + "movement": "movement",
    DBO + "field": "field", DBO + "battle": "battle", DBO + "deathCause": "cause of death",
    DBO + "profession": "profession", DBO + "language": "language", DBO + "influencedBy": "person",
    DBO + "knownFor": "subject",
}


class SubqueryDescription:
    """A conjunct's object written as "the {head} that {part} and {part}" (D1): `parts` are (rel, obj) of the
    sub-query's facts about the value, `rel` already in the singular."""

    def __init__(self, head: str, parts: list):
        self.head, self.parts = head, parts


def _subquery_descriptions(query: ast.Query, group: ast.GroupGraphPattern) -> dict[str, list]:
    """Projected variable -> the (rel, obj) parts of a D1 sub-query in `group`: `?v q V` as q's clause in the
    singular ("is located in Ghana"), `Y q ?v` as "is the {noun} of Y" (`RELATION_NOUN_LEXICON`). A fact with
    no wording is an error."""
    out: dict[str, list] = {}
    for elt in group.elements:
        if not isinstance(elt, ast.SubSelectPattern):
            continue
        sub = elt.query
        items = sub.select_clause.items if isinstance(sub.select_clause, ast.SelectClauseItems) else ()
        if len(items) != 1 or not isinstance(items[0], ast.SelectVar):
            continue
        var = items[0].var
        parts = []
        for block in sub.where.elements:
            for tss in getattr(block, "triples", ()):
                for vo in tss.property_list:
                    pred = resolve_iri(vo.verb.iri, query.prologue)
                    if tss.subject == var:
                        lex = _predicate_entry(pred, 0)
                        if lex is None:
                            raise ValueError(f"no PREDICATE_LEXICON entry for the D1 fact {pred!r}")
                        rel, _ = _split_template(lex["clause"], "")
                        parts.append((_singularize_verb_phrase(rel), vo.objects[0]))
                    else:
                        noun = RELATION_NOUN_LEXICON.get(pred)
                        if noun is None:
                            raise ValueError(f"no RELATION_NOUN_LEXICON entry for the D1 fact {pred!r}")
                        parts.append((f"is the {noun} of", tss.subject))
        out[var.name] = parts
    return out


#: "before Kwame Nkrumah was born" (`RelativeDateCondition`, 2026-11-12): the event of a date predicate, said
#: of the reference entity after the comparison ("were born before {R} {event}").
RELATIVE_EVENT_LEXICON: dict[str, str] = {
    DBO + "birthDate": "was born",
    DBO + "deathDate": "died",
}


class RelativeEvent:
    """A comparison's object written as "{entity} {event}" ("Kwame Nkrumah was born")."""

    def __init__(self, entity: ast.IRI, event: str):
        self.entity, self.event = entity, event


def _relative_comparisons(query: ast.Query, group: ast.GroupGraphPattern) -> dict[str, tuple[str, RelativeEvent]]:
    """Own date variable -> (op, its reference), for `FILTER(?d op ?r)` with `R D ?r` in `group` (constant `R`,
    `D` in `RELATIVE_EVENT_LEXICON`): the RelativeDateCondition shape."""
    refs: dict[str, RelativeEvent] = {}
    for elt in group.elements:
        if isinstance(elt, ast.TriplesBlock):
            for tss in elt.triples:
                if isinstance(tss.subject, ast.IRI):
                    for vo in tss.property_list:
                        if isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1 and isinstance(vo.objects[0], ast.Var):
                            event = RELATIVE_EVENT_LEXICON.get(resolve_iri(vo.verb.iri, query.prologue))
                            if event is not None:
                                refs[vo.objects[0].name] = RelativeEvent(tss.subject, event)
    out: dict[str, tuple[str, RelativeEvent]] = {}
    for e in group.elements:
        c = getattr(e, "constraint", None)
        if (isinstance(e, ast.FilterPattern) and isinstance(c, ast.BinaryExpr) and c.op in ("<", ">")
                and isinstance(c.left, ast.VarExpr) and isinstance(c.right, ast.VarExpr) and c.right.var.name in refs):
            out[c.left.var.name] = (c.op, refs[c.right.var.name])
    return out


#: SameValue (`AddSameValueCondition`, 2026-11-12): two properties sharing one value, as one whole clause.
SAME_VALUE_LEXICON: dict[tuple[str, str], str] = {
    (DBO + "birthPlace", DBO + "deathPlace"): "died in the place where they were born",
    (DBO + "birthPlace", DBO + "residence"): "live in the place where they were born",
}

#: Decade (`AddDecadeCondition`, 2026-11-12): a date property in a decade, "{decade}" = "1950s".
DECADE_LEXICON: dict[str, str] = {
    DBO + "birthDate": "were born in the {decade}",
    DBO + "deathDate": "died in the {decade}",
}


def _decade_ranges(group: ast.GroupGraphPattern) -> dict[str, int]:
    """Variable -> decade, for `FILTER(?d >= "YYY0-01-01"^^xsd:date && ?d < "YYY0+10-01-01"^^xsd:date)`."""
    out: dict[str, int] = {}
    for e in group.elements:
        c = getattr(e, "constraint", None)
        if not (isinstance(e, ast.FilterPattern) and isinstance(c, ast.BinaryExpr) and c.op == "&&"):
            continue
        lo, hi = c.left, c.right
        if not all(isinstance(x, ast.BinaryExpr) and isinstance(x.left, ast.VarExpr)
                   and isinstance(x.right, ast.LiteralExpr) for x in (lo, hi)):
            continue
        if lo.op != ">=" or hi.op != "<" or lo.left.var != hi.left.var:
            continue
        a, b = lo.right.literal.value, hi.right.literal.value
        if re.fullmatch(r"\d{3}0-01-01", a) and re.fullmatch(r"\d{3}0-01-01", b) and int(b[:4]) - int(a[:4]) == 10:
            out[lo.left.var.name] = int(a[:4])
    return out


#: Age (`AddAgeCondition`, 2026-11-12): the age at death against a round number.
AGE_LEXICON: dict[str, str] = {
    "before": "died before the age of {n}",
    "after": "died at the age of {n} or older",
}


def _age_below_vars(expr) -> "tuple[str, str, int] | None":
    """(birth var, death var, n) when `expr` is `AddAgeCondition`'s `_age_below` shape: `YEAR(?d) - YEAR(?b) < n
    || (...)` (only the leading comparison is read; the rest is the birthday correction)."""
    if not (isinstance(expr, ast.BinaryExpr) and expr.op == "||"):
        return None
    cmp = expr.left
    if not (isinstance(cmp, ast.BinaryExpr) and cmp.op == "<" and isinstance(cmp.right, ast.LiteralExpr)
            and isinstance(cmp.left, ast.BinaryExpr) and cmp.left.op == "-"):
        return None
    d, b = cmp.left.left, cmp.left.right
    if not all(isinstance(x, ast.FuncCall) and x.name == "YEAR" and isinstance(x.arg, ast.VarExpr) for x in (d, b)):
        return None
    if not cmp.right.literal.value.isdigit():
        return None
    return b.arg.var.name, d.arg.var.name, int(cmp.right.literal.value)


def _age_conditions(group: ast.GroupGraphPattern) -> dict[str, "tuple[str, int] | None"]:
    """Variable -> ("before" | "after", n) for the death date of an Age filter, None for its birth date (said by
    the same clause)."""
    out: dict[str, tuple[str, int] | None] = {}
    for e in group.elements:
        if not isinstance(e, ast.FilterPattern):
            continue
        c, kind = e.constraint, "before"
        if isinstance(c, ast.NotExpr) and isinstance(c.operand, ast.ParenExpr):
            c, kind = c.operand.inner, "after"
        found = _age_below_vars(c)
        if found:
            birth, death, n = found
            out[death], out[birth] = (kind, n), None
    return out


NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def _distinct_vars(c) -> "set[str] | None":
    """The variables of `?a != ?b`, or of a `&&` of such where every pair of the set is compared (MultiValue)."""
    pairs: set[frozenset] = set()

    def walk(x) -> bool:
        if isinstance(x, ast.BinaryExpr) and x.op == "&&":
            return walk(x.left) and walk(x.right)
        if (isinstance(x, ast.BinaryExpr) and x.op == "!=" and isinstance(x.left, ast.VarExpr)
                and isinstance(x.right, ast.VarExpr)):
            pairs.add(frozenset((x.left.var.name, x.right.var.name)))
            return True
        return False
    if not walk(c):
        return None
    vs = set().union(*pairs)
    return vs if len(pairs) == len(vs) * (len(vs) - 1) // 2 else None


#: Most (`MostValues`, 2026-11-12): "has received the most awards" -- `GROUP BY ?x ORDER BY DESC(COUNT(DISTINCT ?m))
#: LIMIT 1`; plural like every template, singularized with the rest of the question (one answer).
MOST_LEXICON: dict[str, str] = {
    DBO + "occupation": "have the most occupations listed",
    DBO + "award": "have received the most awards",
    DBO + "nationality": "have the most nationalities listed",
    DBO + "team": "have played for the most teams",
    DBO + "genre": "have the most genres listed",
    DBO + "instrument": "play the most instruments",
    DBO + "spouse": "have had the most spouses",
    DBO + "child": "have the most children listed",
    DBO + "party": "have been members of the most parties",
    DBO + "education": "have the most places of education listed",
}
#: `plain="nokg"` (2026-11-22, controlled-2): MOST_LEXICON without "listed".
MOST_LEXICON_NOKG: dict[str, str] = MOST_LEXICON | {
    DBO + "occupation": "have the most occupations",
    DBO + "nationality": "have the most nationalities",
    DBO + "genre": "work in the most genres",
    DBO + "child": "have the most children",
    DBO + "education": "have the most places of education",
}


def _most_count_var(query: ast.Query) -> "str | None":
    """The counted variable of the `MostValues` shape (`GROUP BY` + `ORDER BY DESC(COUNT(DISTINCT ?m))` + `LIMIT 1`)."""
    form = query.form
    if not isinstance(form, ast.SelectQuery):
        return None
    m = form.modifier
    if m.limit != 1 or m.group_by is None or m.order_by is None or len(m.order_by) != 1 or m.offset is not None:
        return None
    c = m.order_by[0]
    if c.direction == "DESC" and isinstance(c.expr, ast.CountCall) and isinstance(c.expr.arg, ast.VarExpr):
        return c.expr.arg.var.name
    return None


def _exactly_counts(query: ast.Query) -> "dict[str, int]":
    """`{counted variable: N}` for the `ExactlyValues` shape, `GROUP BY ?x HAVING (COUNT(DISTINCT ?m) = N)`."""
    form = query.form
    if not isinstance(form, ast.SelectQuery) or form.modifier.group_by is None:
        return {}
    h = form.modifier.having
    if (isinstance(h, ast.BinaryExpr) and h.op == "=" and isinstance(h.left, ast.CountCall) and h.left.distinct
            and isinstance(h.left.arg, ast.VarExpr) and isinstance(h.right, ast.LiteralExpr)
            and h.right.literal.value.isdigit()):
        return {h.left.arg.var.name: int(h.right.literal.value)}
    return {}


#: Alive (`AliveWhenDied`, 2026-11-12): "were alive when X died".
ALIVE_PHRASE = "were alive when"


def _alive_conditions(query: ast.Query, group: ast.GroupGraphPattern) -> dict[str, "RelativeEvent"]:
    """Birth variable -> its reference event ("X died"), for `FILTER(?b < ?r && (!BOUND(?d) || ?d > ?r))` with
    `X D ?r` in `group` (the AliveWhenDied shape)."""
    refs: dict[str, RelativeEvent] = {}
    for elt in group.elements:
        if isinstance(elt, ast.TriplesBlock):
            for tss in elt.triples:
                if isinstance(tss.subject, ast.IRI):
                    for vo in tss.property_list:
                        if isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1 and isinstance(vo.objects[0], ast.Var):
                            event = RELATIVE_EVENT_LEXICON.get(resolve_iri(vo.verb.iri, query.prologue))
                            if event is not None:
                                refs[vo.objects[0].name] = RelativeEvent(tss.subject, event)
    out: dict[str, RelativeEvent] = {}
    for e in group.elements:
        c = getattr(e, "constraint", None)
        if not (isinstance(e, ast.FilterPattern) and isinstance(c, ast.BinaryExpr) and c.op == "&&"):
            continue
        lo, rest = c.left, c.right.inner if isinstance(c.right, ast.ParenExpr) else c.right
        if not (isinstance(lo, ast.BinaryExpr) and lo.op == "<" and isinstance(lo.left, ast.VarExpr)
                and isinstance(lo.right, ast.VarExpr) and lo.right.var.name in refs):
            continue
        if (isinstance(rest, ast.BinaryExpr) and rest.op == "||" and isinstance(rest.left, ast.NotExpr)
                and isinstance(rest.left.operand, ast.BoundCall)):
            out[lo.left.var.name] = refs[lo.right.var.name]
    return out


class _Bare:
    """The object of a conjunct whose `rel` is a whole clause ("have at least two occupations listed")."""


BARE = _Bare()


def _ordinal_superlative(phrase: str, ordinal: str = "second") -> str:
    """"is the oldest" -> "is the second oldest" (`SecondSuperlative`, `OFFSET 1`, 2026-11-12): "second" before
    the superlative ("the oldest", "most recently", "earliest"); an error when none is found."""
    for old, new in ((" the ", f" the {ordinal} "), (" most ", f" {ordinal} most ")):
        if old in f" {phrase} ":
            return f" {phrase} ".replace(old, new, 1).strip()
    words = phrase.split()
    if words and words[-1].endswith("est"):
        return " ".join(words[:-1] + [ordinal, words[-1]])
    raise ValueError(f"no second-place wording for {phrase!r}")


#: "C or a place in C" (`GeneralizePlace`, 2026-11-12): the containment link of the UNION's second branch
#: (`?x p ?place . ?place link C`) and how the phrase names the places inside C. One explicit reading: the
#: question says that a place inside C counts too.
PLACE_LINK_LEXICON: dict[str, str] = {
    DBO + "country": "a place in {place}",
}


class PlaceOrWithin:
    """A conjunct's object written as "C or a place in C" (`GeneralizePlace`)."""

    def __init__(self, place: ast.IRI, phrase: str):
        self.place, self.phrase = place, phrase


def _place_generalizations(query: ast.Query, group: ast.GroupGraphPattern, var: ast.Var) -> list:
    """The conjuncts of `GeneralizePlace`'s UNIONs about `var` in `group`: `{ var p C } UNION { var p ?place .
    ?place link C }` with `link` in `PLACE_LINK_LEXICON` becomes `(p, rel, PlaceOrWithin(C))`."""
    out = []
    for elt in group.elements:
        if not isinstance(elt, ast.GroupOrUnionPattern) or len(elt.branches) != 2:
            continue
        first, second = (b.elements for b in elt.branches)
        if not (len(first) == len(second) == 1 and isinstance(first[0], ast.TriplesBlock)
                and isinstance(second[0], ast.TriplesBlock)):
            continue
        a, b = first[0].triples, second[0].triples
        if len(a) != 1 or len(b) != 2 or a[0].subject != var or b[0].subject != var:
            continue
        (p_vo,), (p2_vo,), (link_vo,) = a[0].property_list, b[0].property_list, b[1].property_list
        place = p_vo.objects[0]
        if not (isinstance(place, ast.IRI) and isinstance(p2_vo.objects[0], ast.Var)
                and b[1].subject == p2_vo.objects[0] and link_vo.objects[0] == place):
            continue
        pred_full = resolve_iri(p_vo.verb.iri, query.prologue)
        phrase = PLACE_LINK_LEXICON.get(resolve_iri(link_vo.verb.iri, query.prologue))
        lex = _predicate_entry(pred_full, 0)
        if phrase is None or lex is None:
            raise ValueError(f"no wording for the place generalization over {pred_full!r}")
        rel, _ = _split_template(lex["clause"], "")
        out.append((pred_full, rel, PlaceOrWithin(place, phrase)))
    return out


def _render_label(
    term: ast.Term,
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
    pred_full: str | None = None,
    singular: bool = False,
) -> str:
    """The text to use for `term` in a built clause: a class-denoting `IRI`
    (`_class_entity_plural`) renders as a lowercase, pluralized common noun
    ("hovercrafts"); a named-individual `IRI` needing a definite article
    (`_needs_definite_article`) renders prefixed with "the" ("the Nobel
    Prize in Literature"); anything else (a named individual not needing
    one, or a literal like a date) renders as `label_of` gives it,
    unchanged. `pred_full`, the predicate `term` is the object of, goes to
    `_class_entity_plural`. With `singular` (the verb is singular), the
    kind of person a `PERSON_CLASS_PREDICATES` object denotes takes the
    indefinite article instead: "Who is an actor?", not "Who is actors?"
    (2026-10-03)."""

    if isinstance(term, SubqueryDescription):
        return f"the {term.head} that " + " and ".join(
            f"{rel} {_render_label(obj, schema, prologue, label_of)}" for rel, obj in term.parts)
    if isinstance(term, RelativeEvent):
        return f"{_render_label(term.entity, schema, prologue, label_of)} {term.event}"
    if isinstance(term, PlaceOrWithin):
        name = _render_label(term.place, schema, prologue, label_of)
        return f"{name} or {term.phrase.format(place=name)}"
    if isinstance(term, RelationDescription):
        return f"the {term.noun} of {_render_label(term.of, schema, prologue, label_of)}"
    raw = label_of(term)
    if isinstance(term, ast.IRI):
        if singular and pred_full in PERSON_CLASS_PREDICATES:
            return _inflect.a(raw.lower())
        plural = _class_entity_plural(term, schema, prologue, raw, pred_full)
        if plural is not None:
            return plural
        if _needs_definite_article(term, prologue, raw):
            return f"the {raw}"
    return raw




LabelOf = Callable[[ast.Term], str]


def _words(*parts: str) -> str:
    """`parts` joined by single spaces (an empty part included as it is)."""
    return " ".join(parts)


# --- Question forms ------------------------------------------------------
# The clauses of a question are said of the answer as their implicit subject. The first clause is the base fact;
# every further conjunct is appended after the clauses before it, with ", and" (positive) or ", but" (negative), so a
# modification's condition always follows the base fact. `_punctuate` attaches the final "?"/"." and the commas.


def _say_base(rel: str, obj: str) -> str:
    """The first clause: "<relation phrase> <object>"."""
    return _words(rel, obj)


def _say_extra(rel: str, obj: str, inner: str) -> str:
    """One more positive conjunct: "<inner>, and <relation phrase> <object>"."""
    return _words(inner, ", and", rel, obj)


def _say_neg(rel: str, obj: str, inner: str) -> str:
    """A negative conjunct (the relation phrase carries the negation): "<inner>, but <relation phrase> <object>"."""
    return _words(inner, ", but", rel, obj)


def _say_base_bare(rel: str) -> str:
    """A first clause with no object ("are the oldest")."""
    return rel


def _say_extra_bare(rel: str, inner: str) -> str:
    """A further conjunct with no object: "<inner>, and <clause>"."""
    return _words(inner, ", and", rel)


def _relative_pronoun(is_human: bool) -> str:
    return "who" if is_human else "that"


def _say_wh(wh: str, clause: str) -> str:
    """"<head> <clauses>?" -- the head is "Who" or "What/Which <plural noun>"."""
    return _words(wh, clause, "?")


def _say_wh_adv(wh: str, adv: str, clause: str) -> str:
    """"<head> <prepositional phrase> <clauses>?" ("What companies in Germany produce ...?")."""
    return _words(wh, adv, clause, "?")


def _say_wh_rel(is_human: bool, wh: str, rel: str, main: str) -> str:
    """"<head> who/that <relative clauses> <main clause>?"."""
    return _words(wh, _relative_pronoun(is_human), rel, main, "?")


def _say_wh_about(wh: str, entity: str, tail: str) -> str:
    """A question about a value of a named entity: "In what year was <entity> born?"."""
    return _words(wh, entity, tail, "?")


def _say_list(quantifier: str, is_human: bool, noun: str, clause: str) -> str:
    """"Name <quantifier> <plural noun> who/that <clauses>."."""
    return _words("Name", quantifier, noun, _relative_pronoun(is_human), clause, ".")


def _say_how_many(noun: str, clause: str) -> str:
    """"How many <plural noun> <clauses>?"."""
    return _words("How many", noun, clause, "?")


def _punctuate(text: str) -> str:
    """No space before "?", "." and ",": the forms above join every part with a space."""
    return text.replace(" ?", "?").replace(" .", ".").replace(" ,", ",")


def _split_template(template: str, obj_label: str) -> tuple[str, str]:
    """`"released after {obj}"`, `"1957-09-05"` -> `("released after",
    "1957-09-05")`. Asserts `{obj}` is the template's own trailing
    placeholder (this pilot's one word-order assumption, see the module
    docstring) rather than silently mishandling a template that doesn't
    follow it."""

    prefix, sep, suffix = template.partition("{obj}")
    if not sep or suffix != "":
        raise ValueError(f"template {template!r} must end with the literal '{{obj}}'")
    return prefix.rstrip(), obj_label


#: `_wh_head`'s fallback when the query variable has no `a <Type>`
#: assertion at all (module docstring, case (e)) -- a fixed, generic head
#: rather than a per-predicate guess at the missing class. See the module
#: docstring for why guessing is deliberately out of scope here.
UNTYPED_WH_HEAD = "Which entities"


#: Wikidata's "human" (`wd:Q5`): every person's `wdt:P31`, with no
#: subclass of it in use, so it plays `dbo:Person`'s part.
WD_HUMAN = "http://www.wikidata.org/entity/Q5"


def _is_person_class(type_full: str | None, schema: SchemaProvider) -> bool:
    if type_full == WD_HUMAN:
        return True
    return type_full is not None and schema.is_subclass_of(ast.IRI(kind="full", text=type_full), PERSON_CLASS)


def _wh_head(type_full: str | None, schema: SchemaProvider, untyped_head: str | None = None) -> str:
    """A class's own plural noun wins over "Who" even for a subclass of
    `dbo:Person` ("What writers ...?", not "Who ...?"): the narrower class
    is exactly what the query says about its answer, and "Who" would drop
    it. Only `dbo:Person` itself (whose "people" entry serves relative
    heads, `_pull_relative`) and a person class with no entry yet read as
    "Who"."""

    if type_full is None:
        return untyped_head or UNTYPED_WH_HEAD
    if type_full in (PERSON_CLASS.text, WD_HUMAN):
        return "Who"
    plural = CLASS_LEXICON.get(type_full)
    if plural is not None:
        return f"What {plural}"
    if _is_person_class(type_full, schema):
        return "Who"
    raise ValueError(f"no CLASS_LEXICON entry for {type_full!r}")


def _textualize_unpunctuated(
    query: ast.Query,
    var: ast.Var,
    schema: SchemaProvider,
    label_of: LabelOf,
    untyped_head: str | None = None,
    variant: int = 0,
    plain: bool | str = False,
) -> str:
    """The question `query` answers via `var`, before `_punctuate` -- generically, from `var`'s own
    triples, not from a hand-authored per-query question form.

    `untyped_head` replaces `UNTYPED_WH_HEAD` when `var` has no `a <Type>`:
    a caller that knows the answers can name what they all are ("Who" when
    every answer is a person -- never for organisations: "Who was founded
    by ...?" is wrong -- "What mountains" when every one is a mountain) -- "Which entities" is not a question a person asks
    (2026-10-03 finding).

    `variant` picks the wording of the predicates that have
    `PREDICATE_VARIANTS` (`_predicate_entry`); 0 is the default one.

    `plain` (2026-11-06, the uniform-question experiment): one structure for
    every question -- the conjuncts in order, joined by ", and" (a negative
    one too: ", and are not ..."), no polish pass (no date/place merge, no
    adverbial, no person-class or compound head, no relative clause), a
    person head "Which people"/"Which person" instead of "Who".
    `plain="other"`: the same, a negative conjunct as "has a value other than
    X" (`OTHER_CLAUSE`: ", and have an occupation other than composer");
    `"listed-a"`, `"listed-b"`: the "listed" wordings (`NEG_STYLES`)."""

    untyped_fallback: "tuple[ast.GroupGraphPattern, ast.TriplesSameSubject] | None" = None
    for group, _rebuild in iter_group_patterns(query):
        for elt in group.elements:
            if not isinstance(elt, ast.TriplesBlock):
                continue
            for tss in elt.triples:
                if tss.subject != var:
                    continue
                type_iri = _rdf_type_of(var, elt)
                if type_iri is not None:
                    return _build_question(query, group, tss, type_iri, schema, label_of, variant=variant, plain=plain)
                if untyped_fallback is None:
                    untyped_fallback = (group, tss)
    if untyped_fallback is not None:
        group, tss = untyped_fallback
        return _build_question(query, group, tss, None, schema, label_of, untyped_head, variant, plain=plain)
    value_question = _value_question(query, var, schema, label_of)
    if value_question is not None:
        return value_question
    # `var` only as an object: "SELECT ?uri { dbr:Matterhorn
    # dbo:firstAscentPerson ?uri }" -- no triple of its own, so an empty
    # one stands in for it and `_inverse_conjuncts` supplies the clause.
    for group, _rebuild in iter_group_patterns(query):
        if _inverse_conjuncts(query, group, var):
            tss = ast.TriplesSameSubject(subject=var, property_list=())
            return _build_question(query, group, tss, None, schema, label_of, untyped_head, variant, plain=plain)
    raise ValueError(f"{var!r} is not the subject of any of its own triples")


def textualize(
    query: ast.Query,
    var: ast.Var,
    schema: SchemaProvider,
    label_of: LabelOf,
    untyped_head: str | None = None,
    variant: int = 0,
    plain: bool | str = False,
) -> str:
    """The English question `query` answers via `var` (see `_textualize_unpunctuated` for the parameters)."""
    return _punctuate(_textualize_unpunctuated(query, var, schema, label_of, untyped_head, variant, plain))


#: The question for a query whose answer is the value of one named entity's
#: predicate (`SELECT ?y { dbr:Norman_Clyde dbo:birthYear ?y }`), `{subj}`
#: standing for that entity (`_value_question`). A year is asked as "In what
#: year", not "When" (2026-10-03 request).
VALUE_QUESTION_LEXICON: dict[str, str] = {
    DBO + "birthYear": "In what year was {subj} born",
    DBO + "deathYear": "In what year did {subj} die",
}

#: `inverse_clause`s for a base query with a fixed subject, `<S> P ?uri`
#: (2026-10-08 request: the same predicate with a fixed subject as
#: well as a fixed object): the answers are the objects, `{obj}` is S --
#: `dbr:Friedrich_Nietzsche dbo:influencedBy ?uri` -> "Who influenced
#: Friedrich Nietzsche?". The predicates whose subjects have many objects.
_INVERSE_CLAUSES: dict[str, str] = {
    "award": "were won by {obj}",
    "bandMember": "are members of {obj}",
    "battle": "involved {obj}",
    "child": "are children of {obj}",
    "commander": "commanded forces in {obj}",
    "influenced": "were influenced by {obj}",
    "influencedBy": "influenced {obj}",
    "product": "are produced by {obj}",
    "spouse": "were married to {obj}",
    "starring": "starred in {obj}",
    "team": "had {obj} as a player",
}
for _local, _inverse in _INVERSE_CLAUSES.items():
    PREDICATE_LEXICON[DBO + _local].setdefault("inverse_clause", _inverse)


# --- Wikidata --------------------------------------------------------------
# Wikidata's direct-claim properties (`wdt:`) reuse the wording of their
# DBpedia analogues (2026-10-08 request: "copy from DBpedia first").
# Each P-id was checked against WDQS the same day (its English label, e.g.
# P69 "educated at"). Only a close analogue is listed: no `dbo:type`
# (Wikidata types with `wdt:P31`), no `dbo:knownFor`, no year-valued
# predicates (Wikidata has dates only). An entry that should read
# differently for Wikidata goes into the table itself; the copy below
# never overwrites one.

WDT = "http://www.wikidata.org/prop/direct/"
WD = "http://www.wikidata.org/entity/"

#: `wdt:` property -> the `dbo:` predicate whose lexicon entries it copies
#: (`PREDICATE_LEXICON`, `PREDICATE_VARIANTS`, `ANSWER_CLASS_LEXICON`,
#: `SUPERLATIVE_LEXICON`, `ADVERBIAL_LEXICON`, `PERSON_CLASS_PREDICATES`,
#: `COMPOUND_HEAD_PREDICATES`, `VALUE_QUESTION_LEXICON`).
WIKIDATA_ANALOGUES: dict[str, str] = {
    WDT + "P17": DBO + "country",
    WDT + "P19": DBO + "birthPlace",
    WDT + "P20": DBO + "deathPlace",
    WDT + "P26": DBO + "spouse",
    WDT + "P27": DBO + "nationality",
    WDT + "P36": DBO + "capital",
    WDT + "P38": DBO + "currency",
    WDT + "P40": DBO + "child",
    WDT + "P50": DBO + "author",
    WDT + "P54": DBO + "team",
    WDT + "P57": DBO + "director",
    WDT + "P58": DBO + "writer",
    WDT + "P61": DBO + "discoverer",
    WDT + "P69": DBO + "almaMater",
    WDT + "P84": DBO + "architect",
    WDT + "P86": DBO + "composer",
    WDT + "P98": DBO + "editor",
    WDT + "P102": DBO + "party",
    WDT + "P106": DBO + "occupation",
    WDT + "P112": DBO + "foundedBy",
    WDT + "P115": DBO + "ground",
    WDT + "P118": DBO + "league",
    WDT + "P122": DBO + "governmentType",
    WDT + "P123": DBO + "publisher",
    WDT + "P127": DBO + "owner",
    WDT + "P131": DBO + "locatedInArea",
    WDT + "P135": DBO + "movement",
    WDT + "P136": DBO + "genre",
    WDT + "P137": DBO + "operator",
    WDT + "P140": DBO + "religion",
    WDT + "P141": DBO + "conservationStatus",
    WDT + "P149": DBO + "architecturalStyle",
    WDT + "P159": DBO + "headquarter",
    WDT + "P161": DBO + "starring",
    WDT + "P162": DBO + "producer",
    WDT + "P166": DBO + "award",
    WDT + "P170": DBO + "creator",
    WDT + "P172": DBO + "ethnicGroup",
    WDT + "P175": DBO + "artist",
    WDT + "P176": DBO + "manufacturer",
    WDT + "P177": DBO + "crosses",
    WDT + "P178": DBO + "developer",
    WDT + "P179": DBO + "series",
    WDT + "P195": DBO + "museum",
    WDT + "P264": DBO + "recordLabel",
    WDT + "P276": DBO + "location",
    WDT + "P277": DBO + "programmingLanguage",
    WDT + "P361": DBO + "isPartOf",
    WDT + "P371": DBO + "presenter",
    WDT + "P403": DBO + "riverMouth",
    WDT + "P421": DBO + "timeZone",
    WDT + "P448": DBO + "launchSite",
    WDT + "P452": DBO + "industry",
    WDT + "P495": DBO + "countryOrigin",
    WDT + "P509": DBO + "deathCause",
    WDT + "P551": DBO + "residence",
    WDT + "P569": DBO + "birthDate",
    WDT + "P570": DBO + "deathDate",
    WDT + "P571": DBO + "foundingDate",
    WDT + "P576": DBO + "dissolutionDate",
    WDT + "P577": DBO + "publicationDate",
    WDT + "P585": DBO + "date",
    WDT + "P606": DBO + "maidenFlight",
    WDT + "P607": DBO + "battle",
    WDT + "P737": DBO + "influencedBy",
    WDT + "P740": DBO + "foundationPlace",
    WDT + "P856": DBO + "website",
    WDT + "P1056": DBO + "product",
    WDT + "P1081": DBO + "humanDevelopmentIndex",
    WDT + "P1082": DBO + "populationTotal",
    WDT + "P1083": DBO + "capacity",
    WDT + "P1128": DBO + "numberOfEmployees",
    WDT + "P1142": DBO + "ideology",
    WDT + "P1303": DBO + "instrument",
    WDT + "P1366": DBO + "successor",
    WDT + "P1416": DBO + "affiliation",
    WDT + "P1477": DBO + "birthName",
    WDT + "P1619": DBO + "openingDate",
    WDT + "P2031": DBO + "activeYearsStartYear",
    WDT + "P2032": DBO + "activeYearsEndDate",
    WDT + "P2043": DBO + "length",
    WDT + "P2044": DBO + "elevation",
    WDT + "P2046": DBO + "areaTotal",
    WDT + "P2047": DBO + "runtime",
    WDT + "P2048": DBO + "height",
    WDT + "P2049": DBO + "width",
    WDT + "P2067": DBO + "mass",
    WDT + "P2120": DBO + "meanRadius",
    WDT + "P2139": DBO + "revenue",
    WDT + "P2295": DBO + "netIncome",
    WDT + "P2386": DBO + "diameter",
    WDT + "P2769": DBO + "budget",
    WDT + "P3999": DBO + "closingDate",
    WDT + "P4552": DBO + "mountainRange",
}

for _table in (
    PREDICATE_LEXICON,
    PREDICATE_VARIANTS,
    ANSWER_CLASS_LEXICON,
    SUPERLATIVE_LEXICON,
    ADVERBIAL_LEXICON,
    VALUE_QUESTION_LEXICON,
):
    for _wdt, _dbo in WIKIDATA_ANALOGUES.items():
        if _dbo in _table and _wdt not in _table:
            _table[_wdt] = _table[_dbo]
PERSON_CLASS_PREDICATES = PERSON_CLASS_PREDICATES | {
    w for w, d in WIKIDATA_ANALOGUES.items() if d in PERSON_CLASS_PREDICATES
}
COMPOUND_HEAD_PREDICATES = COMPOUND_HEAD_PREDICATES | {
    w for w, d in WIKIDATA_ANALOGUES.items() if d in COMPOUND_HEAD_PREDICATES
}


def _value_question(query: ast.Query, var: ast.Var, schema: SchemaProvider, label_of: LabelOf) -> str | None:
    """The `_say_wh_about` question when `query`'s whole pattern is the one
    triple `<entity> P ?var` with P in `VALUE_QUESTION_LEXICON`, else
    `None`: any other element (a type, a `FILTER`, a second triple) would
    be a condition this question can't say."""

    if not isinstance(query.form, ast.SelectQuery) or query.form.modifier.order_by or query.form.modifier.limit:
        return None
    elements = query.form.where.elements
    if len(elements) != 1 or not isinstance(elements[0], ast.TriplesBlock):
        return None
    [tss] = elements[0].triples if len(elements[0].triples) == 1 else [None]
    if tss is None or not isinstance(tss.subject, ast.IRI) or len(tss.property_list) != 1:
        return None
    vo = tss.property_list[0]
    if not isinstance(vo.verb, ast.PathIRI) or vo.objects != (var,):
        return None
    template = VALUE_QUESTION_LEXICON.get(resolve_iri(vo.verb.iri, query.prologue))
    if template is None:
        return None
    head, _, tail = template.partition("{subj}")
    entity = _render_label(tss.subject, schema, query.prologue, label_of)
    return _say_wh_about(head.strip(), entity, tail.strip())


def textualize_variants(
    query: ast.Query, var: ast.Var, schema: SchemaProvider, label_of: LabelOf, untyped_head: str | None = None
) -> list[str]:
    """Every distinct `textualize` question over the `PREDICATE_VARIANTS`
    wordings, the default (variant 0) first."""

    questions: list[str] = []
    for variant in range(1 + max((len(v) for v in PREDICATE_VARIANTS.values()), default=0)):
        question = textualize(query, var, schema, label_of, untyped_head, variant)
        if question not in questions:
            questions.append(question)
    return questions


def _minus_exclusions(
    query: ast.Query, group: ast.GroupGraphPattern, subject: ast.Term
) -> dict[str, ast.Term]:
    """`{predicate full IRI: excluded object}` for every top-level `MINUS`
    block in `group` that excludes one specific value of `subject`'s own
    predicate -- the `C2`/`C3` "elsewhere" shape
    (`conditions._apply_iri_valued_condition`)."""

    excludes: dict[str, ast.Term] = {}
    for elt in group.elements:
        if not isinstance(elt, ast.MinusPattern):
            continue
        for m_elt in elt.pattern.elements:
            if not isinstance(m_elt, ast.TriplesBlock):
                continue
            for m_tss in m_elt.triples:
                if m_tss.subject != subject:
                    continue
                for vo in m_tss.property_list:
                    if isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1:
                        excludes[resolve_iri(vo.verb.iri, query.prologue)] = vo.objects[0]
    return excludes


def _inverse_conjuncts(
    query: ast.Query, group: ast.GroupGraphPattern, var: ast.Term, variant: int = 0
) -> "list[Conjunct]":
    """The conjuncts for the triples in `group` that have `var` as their
    object and a constant IRI as their subject (`dbr:Matterhorn
    dbo:firstAscentPerson ?uri` -> "first ascended Matterhorn"), phrased by
    the predicate's `inverse_clause` -- its `{obj}` is that subject, the
    other end of the triple. A triple whose subject is another variable is
    left out (a join, not in this pilot's scope); one whose predicate has
    no `inverse_clause` is an error, never a silent skip."""

    found: "list[Conjunct]" = []
    for elt in group.elements:
        if not isinstance(elt, ast.TriplesBlock):
            continue
        for tss in elt.triples:
            if not isinstance(tss.subject, ast.IRI):
                continue
            for vo in tss.property_list:
                if not isinstance(vo.verb, ast.PathIRI) or var not in vo.objects:
                    continue
                pred_full = resolve_iri(vo.verb.iri, query.prologue)
                lex = _predicate_entry(pred_full, variant) or {}
                if "inverse_clause" not in lex:
                    raise ValueError(f"no PREDICATE_LEXICON inverse_clause for {pred_full!r}")
                rel, _ = _split_template(lex["inverse_clause"], "")
                # "^": the inverse, so no rule for the predicate's own object
                # applies to this subject ("held by rusty varenkamps": the
                # `dbo:occupation` plural, 2026-10-03).
                found.append(("^" + pred_full, rel, tss.subject))
    return found


def _filter_comparisons(
    group: ast.GroupGraphPattern,
) -> dict[str, tuple[str, ast.Literal_]]:
    """`{compared variable name: (">"|"<", threshold literal)}` for every
    top-level `FILTER(var <op> literal)` (or `literal <op> var`, normalized
    to the variable-first form) in `group` -- the `C1` "before"/"after"
    shape (`conditions.AddTemporalCondition.apply`)."""

    filters: dict[str, tuple[str, ast.Literal_]] = {}
    for elt in group.elements:
        if not isinstance(elt, ast.FilterPattern):
            continue
        expr = elt.constraint
        if not isinstance(expr, ast.BinaryExpr) or expr.op not in ("<", ">"):
            continue
        if isinstance(expr.left, ast.VarExpr) and isinstance(expr.right, ast.LiteralExpr):
            filters[expr.left.var.name] = (expr.op, expr.right.literal)
        elif isinstance(expr.right, ast.VarExpr) and isinstance(expr.left, ast.LiteralExpr):
            flipped = {"<": ">", ">": "<"}[expr.op]
            filters[expr.right.var.name] = (flipped, expr.left.literal)
    return filters


def _order_by_superlative(query: ast.Query) -> "tuple[ast.Var, str] | None":
    """If `query`'s top-level `SolutionModifier` is exactly the
    `AddSuperlativeCondition` shape (one `ORDER BY ASC|DESC` condition on a
    bare variable, plus `LIMIT 1`), return `(that variable, "asc"|"desc")`;
    else `None`. Anything else -- no modifier at all, more than one `ORDER
    BY` condition, an `ORDER BY` on a compound expression rather than a bare
    variable, a `LIMIT` other than 1 -- is out of this pilot's narrow scope,
    the same "don't guess, only recognize the one shape a real
    transformation actually produces" discipline `_filter_comparisons`/
    `_minus_exclusions` already follow for `C1`/`C2`/`C3`."""

    form = query.form
    if not isinstance(form, ast.SelectQuery):
        return None
    modifier = form.modifier
    if modifier.limit != 1 or modifier.order_by is None or len(modifier.order_by) != 1:
        return None
    condition = modifier.order_by[0]
    if condition.direction not in ("ASC", "DESC"):
        return None
    if not isinstance(condition.expr, ast.VarExpr):
        return None
    return condition.expr.var, condition.direction.lower()



#: The quantifier of a list question, whatever the `LIMIT`: "Name a few ..."
#: (2026-10-08 decision; it was the count, "Name twenty ...", then
#: "Name some ...", then "Name few ...").
LIST_QUANTIFIER = "a few"


def _list_limit(query: ast.Query) -> int | None:
    """`k` when `query`'s top-level `SolutionModifier` is a bare `LIMIT k`
    (k >= 2, no `ORDER BY`/`OFFSET`): the query asks for any k of its
    answers, phrased as a list request ("Name a few politicians who ...",
    the `_say_list` question form, 2026-10-08). Else `None`."""

    form = query.form
    if not isinstance(form, ast.SelectQuery):
        return None
    modifier = form.modifier
    if modifier.limit is None or modifier.limit < 2 or modifier.order_by or modifier.offset is not None:
        return None
    return modifier.limit

#: (predicate full IRI, clause template's rel-prefix, raw object term) --
#: `Conjunct`s are kept in this un-rendered shape throughout `_build_question`'s
#: middle section (rather than immediately turned into a label string, as
#: the pre-2026-09-20 version did) specifically so `_pull_adverbial`/
#: `_pull_compound_head` still have the *term* to ask "does this denote a
#: class?" of -- `_render_label` only runs once a conjunct has survived
#: both polish passes and is actually about to be rendered into the question.
Conjunct = tuple[str, str, ast.Term]


def _pull_adverbial(
    positive: list[Conjunct],
    negative: list[Conjunct],
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
) -> tuple[str | None, list[Conjunct], list[Conjunct]]:
    """Extract the first conjunct whose predicate has an `ADVERBIAL_LEXICON`
    entry, to render as a bare PP attached to the WH head noun
    (`_say_wh_adv`) instead of a whole separate finite clause chained on
    with "and"/"but" -- e.g. "What companies *in Russia* produce
    hovercrafts?" rather than "What companies produce hovercrafts, and *are
    located in* Russia?". Only called by `_build_question` when at least one
    *other* conjunct (or the superlative) is already present -- an
    adverbial alone would leave the sentence with no verb at all."""

    for i, (pred_full, _rel, obj) in enumerate(positive):
        lex = ADVERBIAL_LEXICON.get(pred_full)
        if lex is not None and "adverbial" in lex:
            adv = lex["adverbial"].replace("{obj}", _render_label(obj, schema, prologue, label_of))
            return adv, positive[:i] + positive[i + 1 :], negative
    for i, (pred_full, _rel, obj) in enumerate(negative):
        lex = ADVERBIAL_LEXICON.get(pred_full)
        if lex is not None and "neg_adverbial" in lex:
            adv = lex["neg_adverbial"].replace("{obj}", _render_label(obj, schema, prologue, label_of))
            return adv, positive, negative[:i] + negative[i + 1 :]
    return None, positive, negative


def _event_of(pred_full: str) -> str:
    """A date or year predicate without its suffix: `birthDate` and
    `birthYear` name one event."""

    return re.sub(r"(Date|Year)$", "", pred_full)


def _merge_date_range(
    positive: list[Conjunct], schema: SchemaProvider, prologue: ast.Prologue, label_of: LabelOf
) -> list[Conjunct]:
    """`positive` with an "after" and a "before" comparison of one event
    folded into one "between" conjunct, at the first one's position: "were
    born between 1910-10-10 and 1950", not "were born after 1910-10-10, and
    were born before 1950" (2026-10-08 decision). The lower bound is
    rendered into the relation, the upper one stays the object. A phrase
    that doesn't end in "after"/"before" right before the date ("were
    active until after") is left as it is."""

    merged = list(positive)
    i = 0
    while i < len(merged):
        pred, rel, obj = merged[i]
        if not isinstance(obj, ast.Literal_) or not rel.endswith((" after", " before")) or " until " in rel:
            i += 1
            continue
        stem = rel.rsplit(" ", 1)[0]
        other = rel.endswith(" after") and " before" or " after"
        match = next((j for j, (p2, r2, o2) in enumerate(merged) if j != i and isinstance(o2, ast.Literal_)
                      and _event_of(p2) == _event_of(pred) and r2 == stem + other), None)
        if match is None:
            i += 1
            continue
        lower, upper = (merged[i], merged[match]) if rel.endswith(" after") else (merged[match], merged[i])
        lower_label = _render_label(lower[2], schema, prologue, label_of, lower[0])
        merged[i] = (upper[0], f"{stem} between {lower_label} and", upper[2])
        del merged[match]
        if match < i:
            i -= 1
        i += 1
    return merged


#: A place predicate and the date predicates of the same event, whose
#: conjuncts read as one clause: "were born in Chicago before 1980-12-03",
#: not "people in Chicago who were born before 1980-12-03" (the adverbial
#: reads as where they are, not where they were born; 2026-10-08
#: finding). The verb the place goes after, in the date's clause.
EVENT_PLACE_DATES: dict[str, tuple[tuple[str, ...], str]] = {
    DBO + "birthPlace": ((DBO + "birthDate", DBO + "birthYear"), "born"),
    DBO + "deathPlace": ((DBO + "deathDate", DBO + "deathYear"), "died"),
}


def _merge_place_and_date(
    positive: list[Conjunct], schema: SchemaProvider, prologue: ast.Prologue, label_of: LabelOf
) -> list[Conjunct]:
    """`positive` with each `EVENT_PLACE_DATES` place conjunct folded into
    the comparison conjunct of its date, at the place's position: "were born
    in Chicago before {date}". A place without a compared date, or one only
    excluded (`MINUS`), stays as it is."""

    merged = list(positive)
    for place_pred, (date_preds, verb) in EVENT_PLACE_DATES.items():
        places = [i for i, (pred, _, _) in enumerate(merged) if pred == place_pred]
        dates = [i for i, (pred, rel, _) in enumerate(merged) if pred in date_preds and f"{verb} " in rel]
        if len(places) != 1 or len(dates) != 1:
            continue
        (p,), (d,) = places, dates
        place_label = _render_label(merged[p][2], schema, prologue, label_of, place_pred)
        date_pred, date_rel, threshold = merged[d]
        merged[p] = (date_pred, date_rel.replace(f"{verb} ", f"{verb} in {place_label} ", 1), threshold)
        del merged[d]
    return merged


def _render_conjunct_chain(
    positive: list[Conjunct],
    negative: list[Conjunct],
    superlative_phrase: str | None,
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
    singular: bool = False,
    plain: bool | str = False,
) -> str:
    """The clause chain for `positive`/`negative`/`superlative_phrase`,
    in the fixed surface order `_say_base`/`_say_extra` already impose
    (positive conjuncts in list order, then negative conjuncts in list
    order, then the superlative -- last, since the `ORDER BY` ranks the
    answers of all the other conditions, `MINUS` included: "..., but is not
    a citizen of the Philippines is the oldest", not "..., and is the
    oldest, but is not ..." (2026-10-08 finding); with no positive
    conjunct the superlative is the base clause, before the negative ones
    -- `_say_extra`/`_say_neg`
    both put their own `inner` argument *first*, so a later-wrapped conjunct
    surfaces *later* in the sentence, matching Python list order directly).
    Factored out of `_build_question` (2026-09-20) so `_say_wh_rel` can call it
    twice -- once for the conjuncts folded into a relative clause, once
    (trivially) for the one left as the main clause -- instead of only ever
    building one whole-question chain. Requires at least one of
    `positive`/`superlative_phrase` (a bare `negative`-only chain has no verb
    of its own to carry the sentence, same restriction `_build_question`'s own
    "nothing to build a question from" guard already enforces before this
    is ever called)."""

    if positive:
        base_pred, base_rel, base_obj = positive[0]
        base_label = _render_label(base_obj, schema, prologue, label_of, base_pred, singular)
        clauses = _say_base(base_rel, base_label)
        for pred_full, rel, obj in positive[1:]:
            if obj is BARE:  # a whole clause: "have at least two occupations listed"
                clauses = _say_extra_bare(rel, clauses)
                continue
            obj_label = _render_label(obj, schema, prologue, label_of, pred_full, singular)
            clauses = _say_extra(rel, obj_label, clauses)
    else:
        assert superlative_phrase is not None
        clauses = _say_base_bare(superlative_phrase)

    for pred_full, rel, obj in negative:
        obj_label = _render_label(obj, schema, prologue, label_of, pred_full, singular or plain in NEG_STYLES)
        if plain in NEG_STYLES:  # "other than actress", not "an actress" (mass nouns: "an entrepreneurship")
            obj_label = re.sub(r"^(?:a|an) ", "", obj_label)
            if (plain != "other" and pred_full not in PERSON_CLASS_PREDICATES and obj_label.islower()
                    and " " not in obj_label):  # a pluralized class noun ("politicians", dbo:profession)
                obj_label = _inflect.singular_noun(obj_label) or obj_label
        say = _say_extra if plain else _say_neg  # plain: ", and are not ..."
        clauses = say(rel, obj_label, clauses)

    if positive and superlative_phrase is not None:
        clauses = _say_extra_bare(superlative_phrase, clauses)
    return clauses


def _surface_order(
    positive: list[Conjunct], negative: list[Conjunct], superlative_phrase: str | None
) -> "list[tuple[str, int] | str]":
    """A conjunct's position in the fixed surface order
    `_render_conjunct_chain` renders in -- `("pos", i)`/`("neg", i)` index
    into `positive`/`negative`, `"sup"` is the superlative phrase (there is
    at most one). `_pull_relative` uses this to find the *last* conjunct in
    surface order, independent of which of the three lists it happens to
    live in."""

    order: "list[tuple[str, int] | str]" = [("pos", i) for i in range(len(positive))]
    negatives = [("neg", i) for i in range(len(negative))]
    if superlative_phrase is None:
        return order + negatives
    return order + negatives + ["sup"] if positive else ["sup"] + negatives


def _pull_relative(
    wh: str,
    is_human: bool,
    is_singular: bool,
    positive: list[Conjunct],
    negative: list[Conjunct],
    superlative_phrase: str | None,
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
) -> "tuple[str, str, str, str] | None":
    """If at least two conjuncts remain, split them at the *last* one (in
    the fixed surface order `_render_conjunct_chain` renders) -- everything
    before it becomes a relative clause modifying the WH head noun, the
    last one alone becomes the sentence's own main clause. Returns
    `(anim, new_wh, rel_text, main_text)`, or `None` if fewer than two
    conjuncts remain (nothing to split -- the existing plain chain already
    reads as one clause). `new_wh` turns a bare "Who" into "Which people"
    (then singularized to "Which person" when `is_singular`, since it's
    built fresh right here and `_build_question`'s own upfront singularization
    pass runs too early to reach it -- see its docstring): "Who that ...?"
    isn't grammatical, unlike "What companies that ...?", so a relative
    clause needs `Who` to become an explicit head noun it can attach a
    relative pronoun to (`CLASS_LEXICON`'s own `dbo:Person -> "people"`
    entry, otherwise unreachable per its own comment). `anim` is the
    flag (human or not) `_say_wh_rel` uses to
    pick that pronoun ("who" vs "that") -- takes `is_human` as its own
    explicit argument (2026-09-21 fix) rather than re-deriving it from `wh
    == "Who"` here: once `_pull_person_class_head` has already replaced a
    `Who` head with a person-denoting plural noun ("Which novelists"), the
    head no longer literally *is* `"Who"` but still denotes people, so a
    literal-string check would wrongly pick "novelists **that** won ..."
    over "novelists **who** won ..." -- a real bug caught by regenerating
    the benchmark right after that feature landed."""

    order = _surface_order(positive, negative, superlative_phrase)
    if len(order) < 2:
        return None
    *rel_keys, main_key = order

    rel_positive = [c for i, c in enumerate(positive) if ("pos", i) in rel_keys]
    rel_negative = [c for i, c in enumerate(negative) if ("neg", i) in rel_keys]
    rel_superlative = superlative_phrase if "sup" in rel_keys else None
    rel_text = _render_conjunct_chain(rel_positive, rel_negative, rel_superlative, schema, prologue, label_of)

    if main_key == "sup":
        main_text = _say_base_bare(superlative_phrase)
    else:
        kind, i = main_key
        pred_full, rel, obj = (positive if kind == "pos" else negative)[i]
        obj_label = _render_label(obj, schema, prologue, label_of, pred_full)
        main_text = _say_base(rel, obj_label)

    anim = is_human
    new_wh = "Which people" if wh == "Who" else wh
    if is_singular:
        new_wh = _singularize_wh_noun(new_wh)
    return anim, new_wh, rel_text, main_text


def _pull_compound_head(
    wh: str,
    positive: list[Conjunct],
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
) -> tuple[str, list[Conjunct]]:
    """Extract the first conjunct whose predicate is in
    `COMPOUND_HEAD_PREDICATES` and whose object denotes a generic class,
    folding it into the WH head noun as an attributive compound ("What
    *hovercraft* companies ...?") instead of a whole base clause about it.
    Only called by `_build_question` for a "What <plural>" head (never "Who")
    and when at least one *other* conjunct (or the superlative) is already
    present, same reasoning as `_pull_adverbial`."""

    for i, (pred_full, _rel, obj) in enumerate(positive):
        if pred_full not in COMPOUND_HEAD_PREDICATES or not isinstance(obj, ast.IRI):
            continue
        raw = label_of(obj)
        if _class_entity_plural(obj, schema, prologue, raw) is None:
            continue
        new_wh = f"What {raw.lower()} {wh[len('What '):]}"
        return new_wh, positive[:i] + positive[i + 1 :]
    return wh, positive


def _pull_person_class_head(
    wh: str,
    positive: list[Conjunct],
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
) -> tuple[str, list[Conjunct]]:
    """Extract the first conjunct whose predicate is in
    `PERSON_CLASS_PREDICATES` and whose object denotes a class of people,
    replacing the bare "Who" WH head outright with that class's own plural
    noun ("Which novelists ...?") instead of leaving a separate clause ("...
    are novelists") or a relative clause ("people that ... are novelists")
    for `_pull_relative` to build later. Also replaces a narrower person
    class's own head ("What writers" -> "Which novelists": the occupation
    noun is the more specific of the two, and keeping both would need
    "writers who are novelists", whose object noun can't agree in number
    under a singular superlative). Only called by `_build_question` for a
    person-class head -- this predicate always denotes membership in a
    subclass of `dbo:Person`, so *replacing* the head is what reads naturally, unlike
    `_pull_compound_head`'s attributive "hovercraft companies" ("novelist
    people" is not how English says this) -- and only when at least one
    *other* conjunct is already present, same reasoning as
    `_pull_adverbial`/`_pull_compound_head`."""

    for i, (pred_full, _rel, obj) in enumerate(positive):
        if pred_full not in PERSON_CLASS_PREDICATES or not isinstance(obj, ast.IRI):
            continue
        raw = label_of(obj)
        plural = _class_entity_plural(obj, schema, prologue, raw, pred_full)
        if plural is None:
            continue
        return f"Which {plural}", positive[:i] + positive[i + 1 :]
    return wh, positive


def _list_question(
    count: int,
    wh: str,
    is_human: bool,
    adv_text: str | None,
    positive: list[Conjunct],
    negative: list[Conjunct],
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
    plain: bool | str = False,
) -> str:
    """The `_say_list` question for a bare `LIMIT count` (`_list_limit`):
    "Name a few politicians who attended Universiti Malaya." The head noun
    is `wh` without "What"/"Which" ("people" for "Who"), followed by the
    adverbial if `_pull_adverbial` took one, and every remaining conjunct
    goes into one relative clause, in the plural (no `_pull_relative`
    split: the request itself carries no verb of the answers')."""

    if wh == "Who":
        noun = "people"
    elif wh.startswith(("What ", "Which ")):
        noun = wh.split(" ", 1)[1]
    else:
        raise ValueError(f"no list-question noun for the head {wh!r}")
    if adv_text is not None:
        noun = f"{noun} {adv_text}"
    clauses = _render_conjunct_chain(positive, negative, None, schema, prologue, label_of, plain=plain)
    return _say_list(LIST_QUANTIFIER, is_human or wh == "Who", noun, clauses)


def _counted_var(query: ast.Query) -> "ast.Var | None":
    """The variable a `CountAnswers` query counts (`SELECT (COUNT(DISTINCT ?x) AS ?count)`, 2026-11-12), or None."""
    form = query.form
    if not isinstance(form, ast.SelectQuery) or not isinstance(form.select_clause, ast.SelectClauseItems):
        return None
    items = form.select_clause.items
    if len(items) != 1 or not isinstance(items[0], ast.SelectExprAsVar):
        return None
    expr = items[0].expr
    if isinstance(expr, ast.CountCall) and expr.distinct and isinstance(expr.arg, ast.VarExpr):
        return expr.arg.var
    return None


def _count_question(
    wh: str,
    adv_text: str | None,
    positive: list[Conjunct],
    negative: list[Conjunct],
    schema: SchemaProvider,
    prologue: ast.Prologue,
    label_of: LabelOf,
    plain: bool | str = False,
) -> str:
    """The `_say_how_many` question for a counted variable (`_counted_var`): "How many people were born in Accra?"
    The head noun as in `_list_question`, every conjunct in the plural (2026-11-12, the harder-mutations step)."""

    if wh == "Who":
        noun = "people"
    elif wh.startswith(("What ", "Which ")):
        noun = wh.split(" ", 1)[1]
    else:
        raise ValueError(f"no how-many noun for the head {wh!r}")
    if adv_text is not None:
        noun = f"{noun} {adv_text}"
    clauses = _render_conjunct_chain(positive, negative, None, schema, prologue, label_of, plain=plain)
    return _say_how_many(noun, clauses)


def _build_question(
    query: ast.Query,
    group: ast.GroupGraphPattern,
    tss: ast.TriplesSameSubject,
    type_iri: "ast.IRI | None",
    schema: SchemaProvider,
    label_of: LabelOf,
    untyped_head: str | None = None,
    variant: int = 0,
    plain: bool | str = False,
) -> str:
    type_full = resolve_iri(type_iri, query.prologue) if type_iri is not None else None
    wh = _wh_head(type_full, schema, untyped_head)
    # Taken from the class, not from `wh`: a person class with its own noun
    # ("What writers") and `_pull_person_class_head`'s rewrite of a bare
    # "Who" ("Which novelists") both still denote people although the head
    # is not literally "Who" -- `_pull_relative` needs this to pick the right
    # relative pronoun (see its own docstring).
    is_human = _is_person_class(type_full, schema)
    filters = _filter_comparisons(group)
    hops = _relation_hops(query, group)
    relative = _relative_comparisons(query, group)
    decades = _decade_ranges(group)
    ages = _age_conditions(group)
    alive = _alive_conditions(query, group)
    # SameValue: a variable that is the object of exactly two of the subject's properties, a lexicon pair
    users: dict[str, list[str]] = {}
    for vo in tss.property_list:
        if isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1 and isinstance(vo.objects[0], ast.Var):
            users.setdefault(vo.objects[0].name, []).append(resolve_iri(vo.verb.iri, query.prologue))
    same_value = {v: SAME_VALUE_LEXICON[tuple(ps)] for v, ps in users.items()
                  if len(ps) == 2 and tuple(ps) in SAME_VALUE_LEXICON}
    subqueries = _subquery_descriptions(query, group)
    # `FILTER(?a != ?b)` between two variables: the AddMultiValueCondition shape
    # `FILTER(?a != ?b [&& ...])` between variables: the AddMultiValueCondition shape (k = 2, 3, ...)
    distinct_pairs = {frozenset(vs) for e in group.elements if isinstance(e, ast.FilterPattern)
                      for vs in [_distinct_vars(e.constraint)] if vs}
    exactly = _exactly_counts(query)
    most_var = _most_count_var(query)
    minus_excludes = _minus_exclusions(query, group, tss.subject)
    order_by = _order_by_superlative(query)
    sorted_var, direction = order_by if order_by is not None else (None, None)
    list_count = _list_limit(query)
    modifier = query.form.modifier if isinstance(query.form, ast.SelectQuery) else None
    if (modifier is not None and modifier.limit is not None and order_by is None and list_count is None
            and most_var is None):
        # Read as a plain question, the limit would go unsaid.
        raise ValueError(f"no question for LIMIT {modifier.limit}: only a bare LIMIT >= 2 or a superlative LIMIT 1")

    positive: list[Conjunct] = []
    negative: list[Conjunct] = []
    superlative_phrase: str | None = None

    for vo in tss.property_list:
        if isinstance(vo.verb, ast.RdfTypeAbbrev):
            continue
        if (isinstance(vo.verb, ast.PathIRI) and len(vo.objects) >= 2
                and frozenset(o.name for o in vo.objects if isinstance(o, ast.Var)) in distinct_pairs):
            pred_full = resolve_iri(vo.verb.iri, query.prologue)
            if pred_full not in MULTI_VALUE_LEXICON:
                raise ValueError(f"no MULTI_VALUE_LEXICON entry for {pred_full!r}")
            k = len(vo.objects)
            if k not in NUMBER_WORDS:
                raise ValueError(f"no wording for at least {k} values")
            mv = MULTI_VALUE_LEXICON_NOKG if plain == "nokg" else MULTI_VALUE_LEXICON
            positive.append((pred_full, mv[pred_full].replace("at least two", f"at least {NUMBER_WORDS[k]}"), BARE))
            continue
        if (isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1 and isinstance(vo.objects[0], ast.Var)
                and vo.objects[0].name in exactly):  # "have received exactly two awards" (ExactlyN)
            pred_full = resolve_iri(vo.verb.iri, query.prologue)
            if pred_full not in MULTI_VALUE_LEXICON:
                raise ValueError(f"no MULTI_VALUE_LEXICON entry for {pred_full!r}")
            n = exactly[vo.objects[0].name]
            if n not in NUMBER_WORDS:
                raise ValueError(f"no wording for exactly {n} values")
            mv = MULTI_VALUE_LEXICON_NOKG if plain == "nokg" else MULTI_VALUE_LEXICON
            positive.append((pred_full, mv[pred_full].replace("at least two", f"exactly {NUMBER_WORDS[n]}"), BARE))
            continue
        if (most_var is not None and isinstance(vo.verb, ast.PathIRI) and len(vo.objects) == 1
                and isinstance(vo.objects[0], ast.Var) and vo.objects[0].name == most_var):
            pred_full = resolve_iri(vo.verb.iri, query.prologue)
            if pred_full not in MOST_LEXICON:
                raise ValueError(f"no MOST_LEXICON entry for {pred_full!r}")
            superlative_phrase = (MOST_LEXICON_NOKG if plain == "nokg" else MOST_LEXICON)[pred_full]
            continue
        if not isinstance(vo.verb, ast.PathIRI) or len(vo.objects) != 1:
            continue
        pred_full = resolve_iri(vo.verb.iri, query.prologue)
        obj = vo.objects[0]

        if isinstance(obj, ast.Var) and obj.name in same_value:  # "died in the place where they were born"
            if not any(c[2] is BARE and c[1] == same_value[obj.name] for c in positive):
                positive.append((pred_full, same_value[obj.name], BARE))
            continue
        if isinstance(obj, ast.Var) and obj.name in alive:  # "were alive when X died"
            positive.append((pred_full, ALIVE_PHRASE, alive[obj.name]))
            continue
        if isinstance(obj, ast.Var) and obj.name in ages:  # "died before the age of 50"
            if ages[obj.name] is not None:
                kind, n = ages[obj.name]
                positive.append((pred_full, AGE_LEXICON[kind].format(n=n), BARE))
            continue
        if isinstance(obj, ast.Var) and obj.name in decades:  # "were born in the 1950s"
            if pred_full not in DECADE_LEXICON:
                raise ValueError(f"no DECADE_LEXICON entry for {pred_full!r}")
            positive.append((pred_full, DECADE_LEXICON[pred_full].format(decade=f"{decades[obj.name]}s"), BARE))
            continue
        if isinstance(obj, ast.Var) and obj.name in relative:  # "were born before Kwame Nkrumah was born"
            lex = _predicate_entry(pred_full, variant)
            if lex is None:
                raise ValueError(f"no PREDICATE_LEXICON entry for compared {pred_full!r}")
            op, reference = relative[obj.name]
            rel, _ = _split_template(lex["compare_after"] if op == ">" else lex["compare_before"], "")
            positive.append((pred_full, rel, reference))
            continue
        if isinstance(obj, ast.Var):
            compare = filters.get(obj.name)
            # A comparison or superlative the lexicon can't phrase is an
            # error, never a silent skip: dropping it would leave a question
            # that no longer says what the query asks.
            if compare is not None:
                lex = _predicate_entry(pred_full, variant)
                if lex is None:
                    raise ValueError(f"no PREDICATE_LEXICON entry for compared {pred_full!r}")
                op, threshold = compare
                template = lex["compare_after"] if op == ">" else lex["compare_before"]
                rel, _ = _split_template(template, "")
                positive.append((pred_full, rel, threshold))
                continue
            if sorted_var is not None and obj == sorted_var:
                sup_lex = SUPERLATIVE_LEXICON.get(pred_full)
                if sup_lex is None or direction not in sup_lex:
                    raise ValueError(f"no SUPERLATIVE_LEXICON entry for {pred_full!r} ({direction})")
                superlative_phrase = sup_lex[direction]
                offset = query.form.modifier.offset
                if offset in (1, 2):  # Superlative2 / Superlative3
                    superlative_phrase = _ordinal_superlative(superlative_phrase, {1: "second", 2: "third"}[offset])
                elif offset is not None:
                    raise ValueError(f"no wording for a superlative with OFFSET {offset}")
                continue
            if obj.name in subqueries:  # D1: "... born in the place that is located in Ghana and ..."
                lex = _predicate_entry(pred_full, variant)
                head = SUBQUERY_HEAD_LEXICON.get(pred_full)
                if lex is None or head is None:
                    raise ValueError(f"no D1 wording for {pred_full!r}")
                rel, _ = _split_template(lex["clause"], "")
                positive.append((pred_full, rel, SubqueryDescription(head, subqueries[obj.name])))
                continue
            if obj.name in hops:  # D2: "... born in the capital of Ghana"
                lex = _predicate_entry(pred_full, variant)
                if lex is None:
                    raise ValueError(f"no PREDICATE_LEXICON entry for {pred_full!r}")
                rel, _ = _split_template(lex["clause"], "")
                positive.append((pred_full, rel, hops[obj.name]))
                continue
            continue  # an unconstrained "elsewhere" binder: no info on its own

        lex = _predicate_entry(pred_full, variant)
        if lex is None:
            raise ValueError(f"no PREDICATE_LEXICON entry for {pred_full!r}")
        rel, _ = _split_template(lex["clause"], "")
        positive.append((pred_full, rel, obj))

    # MINUS-excluded predicates (the C2/C3 "elsewhere" shape: bound to a
    # free var above, which the loop skipped as carrying no info on its
    # own -- the real conjunct is this exclusion instead).
    for pred_full, excluded_obj in minus_excludes.items():
        if plain in NEG_STYLES:
            if pred_full not in NEG_STYLES[plain]:
                raise ValueError(f"no {plain} template for excluded {pred_full!r}")
            rel, _ = _split_template(NEG_STYLES[plain][pred_full], "")
            negative.append((pred_full, rel, excluded_obj))
            continue
        lex = _predicate_entry(pred_full, variant)
        if lex is None or "neg_clause" not in lex:
            raise ValueError(f"no PREDICATE_LEXICON neg_clause for excluded {pred_full!r}")
        rel, _ = _split_template(lex["neg_clause"], "")
        negative.append((pred_full, rel, excluded_obj))

    # The inverse conjuncts first: in a base query with a fixed subject
    # (`<S> P ?uri`) the inverse triple is the base fact, and it read last
    # ("people who died before 1900-08-25, and influenced Friedrich Hayek",
    # 2026-10-08).
    positive = _inverse_conjuncts(query, group, tss.subject, variant) + _place_generalizations(query, group, tss.subject) + positive

    if not positive and superlative_phrase is None:
        raise ValueError("no positive (base) conjunct found -- nothing to build a question from")

    # Singular-number enforcement (2026-09-21 finding: "Which
    # novelists who won the Nobel Prize in Literature are the oldest?"
    # should read "novelist"/"is", not "novelists"/"are" -- `LIMIT 1` means
    # exactly one row comes back). `superlative_phrase is not None` is the
    # only case in this pilot's scope that actually *proves* that
    # (`_order_by_superlative` only ever returns non-`None` for a `LIMIT 1`
    # query) -- done here, before any polish pass runs, so every one of
    # them (all of which just forward a `Conjunct`'s `rel` string verbatim,
    # never re-deriving it) ends up working with already-singularized verb
    # text with no further changes needed downstream. The WH head noun
    # itself is handled separately, at each of the three final question-shape
    # branches below (`_singularize_wh_noun`): unlike a conjunct's `rel`,
    # some of those noun phrases (`_pull_relative`'s own "Which people"
    # fallback) don't exist yet at this point in the function.
    is_singular = superlative_phrase is not None
    if is_singular:
        positive = [(pred, _singularize_verb_phrase(rel), obj) for pred, rel, obj in positive]
        negative = [(pred, _singularize_verb_phrase(rel), obj) for pred, rel, obj in negative]
        superlative_phrase = _singularize_verb_phrase(superlative_phrase)

    counted = _counted_var(query)
    if plain:
        if counted is not None:
            return _count_question(wh, None, positive, negative, schema, query.prologue, label_of, plain=plain)
        if list_count is not None:
            return _list_question(list_count, wh, is_human, None, positive, negative, schema, query.prologue,
                                  label_of, plain=plain)
        if wh == "Who":
            wh = "Which people"
        clauses = _render_conjunct_chain(positive, negative, superlative_phrase, schema, query.prologue, label_of,
                                      singular=is_singular, plain=plain)
        return _say_wh(_singularize_wh_noun(wh) if is_singular else wh, clauses)

    positive = _merge_date_range(positive, schema, query.prologue, label_of)
    positive = _merge_place_and_date(positive, schema, query.prologue, label_of)

    # Two "make it read more naturally" polish passes (2026-09-20): each
    # only pulls a conjunct out when something else is still left to carry
    # the sentence's own verb, so neither can ever empty the clause out
    # from under the other.
    adv_text: str | None = None
    total = len(positive) + len(negative) + (1 if superlative_phrase is not None else 0)
    if total >= 2:
        adv_text, positive, negative = _pull_adverbial(positive, negative, schema, query.prologue, label_of)

    total = len(positive) + len(negative) + (1 if superlative_phrase is not None else 0)
    if is_human and total >= 2:
        wh, positive = _pull_person_class_head(wh, positive, schema, query.prologue, label_of)

    total = len(positive) + len(negative) + (1 if superlative_phrase is not None else 0)
    if wh.startswith("What ") and total >= 2:
        wh, positive = _pull_compound_head(wh, positive, schema, query.prologue, label_of)

    if counted is not None:
        return _count_question(wh, adv_text, positive, negative, schema, query.prologue, label_of)
    if list_count is not None:
        return _list_question(list_count, wh, is_human, adv_text, positive, negative, schema, query.prologue, label_of)

    # Fourth polish pass (2026-09-20, the "subordinate clause" case): only
    # attempted when no adverbial already fired -- `_say_wh_adv` and
    # `_say_wh_rel` both modify the WH head noun in their own way, and
    # composing both in one question needs a question form this pilot
    # doesn't build yet (no real case has needed it so far, see
    # `common/docs/PLAN.md` phase 5). When it does apply, it always succeeds at
    # turning *some* remaining "and"/"but" chain into a relative clause, so
    # there is no compound-head-style "does this predicate qualify" gate --
    # any two-or-more-conjunct leftover can be split this way.
    total = len(positive) + len(negative) + (1 if superlative_phrase is not None else 0)
    if adv_text is None and total >= 2:
        split = _pull_relative(
            wh, is_human, is_singular, positive, negative, superlative_phrase, schema, query.prologue, label_of
        )
        if split is not None:
            anim, new_wh, rel_text, main_text = split
            return _say_wh_rel(anim, new_wh, rel_text, main_text)

    # A bare "Who" takes a singular verb: "Who is known for World War II?",
    # not "Who are known ...?" (2026-10-03 finding). Only here: a
    # relative clause above has already turned "Who" into "Which people".
    if wh == "Who" and not is_singular:
        positive = [(pred, _singularize_verb_phrase(rel), obj) for pred, rel, obj in positive]
        negative = [(pred, _singularize_verb_phrase(rel), obj) for pred, rel, obj in negative]
    clauses = _render_conjunct_chain(
        positive, negative, superlative_phrase, schema, query.prologue, label_of, singular=is_singular or wh == "Who"
    )

    if is_singular:
        wh = _singularize_wh_noun(wh)
    if adv_text is not None:
        return _say_wh_adv(wh, adv_text, clauses)
    return _say_wh(wh, clauses)
