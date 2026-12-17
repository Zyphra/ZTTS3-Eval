"""Families of `scripts/prep/build_eval_sets.py` kept in their own modules: a text family's module defines
`texts_<family>(lang, n, seed, pool) -> (items, src)` (the contract of the families in build_eval_sets.py), an
item-bank family's `items_<family>(...) -> items` (`bank_items`' contract); each defines `FAMILY_N = {<family>: n}`,
and build_eval_sets.py registers them."""
