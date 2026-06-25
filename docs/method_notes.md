# Method Notes

This tool reconstructs actual stacking sequences from optimized lamination parameters.

## Input

```text
target ξA* = [ξA1*, ξA2*, ξA3*, ξA4*]
target ξD* = [ξD1*, ξD2*, ξD3*, ξD4*]
number of plies
candidate angle set
manufacturing constraints
```

## Output

```text
Top-K candidate layups
reconstructed ξA and ξD
errors with respect to target ξA* and ξD*
objective value
```

## Objective

```text
J = Σ wAi (ξAi - ξAi*)² + Σ wDi (ξDi - ξDi*)² + manufacturing penalties
```

## Current constraints

- Symmetry
- Balance
- Maximum consecutive same-angle plies
- Discrete candidate angle set

A perfect match is not always possible because the optimized lamination parameters may be outside the realizable set for the specified ply number, angle set and manufacturing rules.
