# Learner Notes — Stretch Thu (GraphRAG hybrid retrieval)

## Design decisions

### Vector candidates

I called the Neo4j native vector index using:

CALL db.index.vector.queryNodes('recipe_descriptions', $k, $vector)

I did not tune index parameters because the fixture is already
calibrated on cosine similarity with 384 dimensions
(all-MiniLM-L6-v2). The similarity scores are normalized to [0,1],
which integrates cleanly with the structural boost (+0.1 per field).

I kept candidate-k equal to the returned-k (k=10). Since evaluation
is recall@10, retrieving more candidates and then slicing would not
meaningfully improve results in this small fixture.

---

### Traversal

I fetched context per candidate (one Cypher query per recipe).
Given k ≤ 10 and a 50-recipe fixture, the overhead is negligible.

In a production system, I would batch context retrieval into a
single query to reduce network round-trips.

---

### Fusion

The documented fusion rule boosts recipes that have cuisine, author,
and ingredient edges.

This rule under-performs when a recipe has graph completeness but is
semantically weak for the query. For example, a structurally rich
recipe may still be topically distant from a sensory query.

An alternative rule could:
- Add a boost if the recipe’s cuisine matches the query via
  [:SUBCLASS_OF*0..] traversal.
- Or weight by ingredient overlap between query tokens and
  ingredient names.

This would likely improve cuisine-driven queries such as
regional or taxonomy-specific searches.

---

## Eval observations

The pipeline performs well on cuisine-specific queries (e.g.,
Sichuan dishes). Vector similarity retrieves semantically relevant
recipes, and fusion promotes those with proper graph context.

Queries that rely more on descriptive or sensory language
(e.g., “comforting classics”) depend heavily on the embedding model.
In some cases, vector similarity surfaces lexically similar but
topically distant recipes.

This suggests that MiniLM-L6-v2 works reasonably well for semantic
similarity, but its compact 384-dim representation may miss subtle
domain-specific culinary distinctions.

---

## Production framing

GraphRAG hybrid retrieval combines semantic similarity (vector index)
with explicit relational structure (Cypher traversal).

One example where Neo4j-side fusion improved results is when
context-bare recipes (no cuisine/author/ingredient edges) were
demoted below structurally grounded recipes with similar vector
scores. A vector-only pipeline (e.g., pure Weaviate retrieval)
would not distinguish between these based on graph completeness.

This demonstrates the key principle:
Vectors retrieve candidates; graphs provide structured evidence.