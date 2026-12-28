"""Ontology loading and field mapping: the `bko.ontology` pipeline stage.

The submodules are imported directly, so importing the stage loads nothing heavy: `terms` (the
parsed release as standard-library values), `obo` (the pronto parser), `schema` (the table's row
types), `mapping` (the table), `icd9` (the Diabetes 130 diagnosis and lab rows, and the
`diabetes-groups` frame's group rows), `frames` (the Synthea, Diabetes 130 and `diabetes-groups`
frames), `check` (the table against the releases), `errors`, and `__main__`
(`python -m bko.ontology check`).
"""
