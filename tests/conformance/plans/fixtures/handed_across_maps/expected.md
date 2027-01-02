# handed_across_maps: expected plan contents

One component `Box` over the index set `cell` (3). States `a` (0.05, 1, 2) with `D(a) = -rate a`, and `b` (0) with `D(b) = 0`. Observeds `square = a^2`, `rate = k exp(-square)` `seeded = ifelse(square < least, a + dose, a)`, `ahead = rate seeded`, `shade = exp(-b)`, `pushed = ifelse(square < least, a + shade, a)` and `blended = rate shade`, with the parameters `k` (3, 2, 9), `least` 0.01 and `dose` 0.5.

## crossed

Operators `decay` (`a` and `b`), `seed`, a map `{"Box.a": "Box.seeded"}`, and `note`, a map `{"Box.b": "Box.rate"}`. The schedule is one subcycle with `group` `["cell"]`, `after` `seeding` and the limit `share = 0.1 / rate`, over `sequence[map seed (id seeding), map note (id noting), leaf decay ForwardEuler dt "step"]`.

- `square` is read at child 0 by `seed.map.esm` (through `seeded`) and, through `rate`, by the limit at the entry of child 1, by `note.map.esm` at child 1 and by `decay.rhs.esm` at child 2. Its reads are `{Box.a}`, which the map `seed` writes. The sequence is the child of a subcycle with `group`, so the span crosses child 0 (spec/plan.md §6.14, "Maps a span crosses"), the child `after` names, and holds all four documents.
- `rate` has the same reads. `seed.map.esm` does not define it, so its span opens at child 1, with the limit, `note.map.esm` and `decay.rhs.esm`.
- The span of `square` crosses child 0 and has documents after it, so the group that opens at child 0 takes in the span that opens at child 1 ("Frontiers").
- The frontier of `seed.map.esm` is `square`. That of the three others is `rate`. `rate` is in three frontiers and is kept. `square` is in one, and the definition of `rate` reads it, so it is kept as well.
- `rate` is taken after child 0, so `again` is `[0]`. Both observeds are needed anew after child 0: `seed` writes `a`, which `rate` reads, and the definition of `rate` reads `square`.

```
"handed": [{"node": "root.subcycle", "from": 0, "to": 2, "again": [0],
            "document": "derived/root.subcycle.0.handed.esm",
            "observeds": ["Box.rate", "Box.square"],
            "readers": {"derived/decay.rhs.esm": {"Box.rate": "Box.rate"},
                        "derived/note.map.esm": {"Box.rate": "Box.rate"},
                        "derived/seed.map.esm": {"Box.square": "Box.square"},
                        "derived/share.limit.esm": {"Box.rate": "Box.rate"}}}]
```

Run, each group's substep evaluates the handed document at the entry of child 0, and again before the limits where `seed` changed `a` at the group's cell. At the defaults that is the first cell's first substep, and every later one at which `a` has fallen below 0.1.

## gone

As `crossed`, with the map `mark`, `{"Box.b": "Box.ahead"}`, before `seed`: `sequence[map mark, map seed (id seeding), map note (id noting), leaf decay]`.

- `mark.map.esm` and `seed.map.esm` both define `seeded` and `square`, and `mark.map.esm`, the limit, `note.map.esm` and `decay.rhs.esm` define `rate`. The reads of all three are `{Box.a}`. The spans of `square` and `rate` cross child 1, so one group opens at child 0 and would be evaluated again after child 1.
- No document after child 1 takes `seeded`, and neither `rate` nor `square` reads it, so it is not needed anew after child 1. No span crosses child 1.
- At child 0, `seeded` is in the frontiers of `mark.map.esm` and `seed.map.esm`. `square` is in that of `mark.map.esm`, whose `rate` is not handed on (it has one document on this side), and `seeded` reads it, so both are kept. At child 2, `rate` is in the frontiers of the limit, `note.map.esm` and `decay.rhs.esm`; `square` is in none.

```
"handed": [{"node": "root.subcycle", "from": 0, "to": 1,
            "document": "derived/root.subcycle.0.handed.esm",
            "observeds": ["Box.seeded", "Box.square"],
            "readers": {"derived/mark.map.esm": {"Box.seeded": "Box.seeded", "Box.square": "Box.square"},
                        "derived/seed.map.esm": {"Box.seeded": "Box.seeded"}}},
           {"node": "root.subcycle", "from": 2, "to": 3,
            "document": "derived/root.subcycle.2.handed.esm",
            "observeds": ["Box.rate"],
            "readers": {"derived/decay.rhs.esm": {"Box.rate": "Box.rate"},
                        "derived/note.map.esm": {"Box.rate": "Box.rate"},
                        "derived/share.limit.esm": {"Box.rate": "Box.rate"}}}]
```

## held

Operators `decay`, `push`, a map `{"Box.a": "Box.pushed"}`, and `blend`, a map `{"Box.b": "Box.blended"}`. The subcycle has the same `group` and limit, no `after`, and `sequence[map push, map blend, leaf decay]`; the limit is evaluated at the entry of child 0.

- The reads of `shade` are `{Box.b}`. `push.map.esm` and `blend.map.esm` define it, and `push` does not write `b`, so the span of `shade` holds child 0 without crossing it. The spans of `square` and `rate` read `a`, which `push` writes, and would cross child 0.
- After child 0, `blend.map.esm` takes `shade`, but its value from the entry of child 0 still holds, and the definition of `rate` does not read it. It is not needed anew, so no span crosses child 0.
- At child 0, `shade` is in the frontiers of `push.map.esm` and `blend.map.esm`, and `square` in those of the limit and `push.map.esm`. At child 1, `rate` is in the frontiers of `blend.map.esm` and `decay.rhs.esm`. `blend.map.esm` reads from both groups.

```
"handed": [{"node": "root.subcycle", "from": 0, "to": 1,
            "document": "derived/root.subcycle.0.handed.esm",
            "observeds": ["Box.shade", "Box.square"],
            "readers": {"derived/blend.map.esm": {"Box.shade": "Box.shade"},
                        "derived/push.map.esm": {"Box.shade": "Box.shade", "Box.square": "Box.square"},
                        "derived/share.limit.esm": {"Box.square": "Box.square"}}},
           {"node": "root.subcycle", "from": 1, "to": 2,
            "document": "derived/root.subcycle.1.handed.esm",
            "observeds": ["Box.rate"],
            "readers": {"derived/blend.map.esm": {"Box.rate": "Box.rate"},
                        "derived/decay.rhs.esm": {"Box.rate": "Box.rate"}}}]
```

## apart

The same run config with `"passes": {"handed_observeds": false}`: no `handed`, no handed document, and every document as without the pass. Its results are the same bits.
