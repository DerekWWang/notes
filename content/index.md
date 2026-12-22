---
title: Derek's Notes
description: Articles, research, and day-to-day notes by Derek Wang on LLMs, distillation, mixture of experts, and post-training.
---

Things I write while learning and building. The pieces I'd point you to first are at the top. More about me is at [rak505.dev](https://rak505.dev).

## Featured

```base
formulas:
  published: note.date.format("MMM D, YYYY")
filters:
  and:
    - featured == true
views:
  - type: cards
    name: Featured
    order:
      - title
      - description
      - kind
      - formula.published
    sort:
      - property: date
        direction: DESC
    image: note.cover
    imageAspectRatio: 0.6
    cardSize: 220
```

## Everything else

```base
formulas:
  published: note.date.format("MMM D, YYYY")
filters:
  and:
    - file.ext == "md"
    - kind != null
    - featured != true
views:
  - type: table
    name: Notes
    order:
      - title
      - kind
      - formula.published
    sort:
      - property: date
        direction: DESC
```
