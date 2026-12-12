```@meta
CurrentModule = DataSplits
```

# Duplex

The **Duplex algorithm** [sneeValidation77](@cite) builds the training and test sets **simultaneously** by alternating
maximin selection, so that both cohorts cover the feature space.

Kennard–Stone selects only the training set; whatever is left over becomes the test set. Duplex removes this asymmetry:
the test set is chosen by the same criterion as the training set.

## How it works

1. Find the most distant pair (i, j) in X. Assign i to train and j to test.
2. Keep, for every unassigned sample, its minimum distance to the **train** set and to the **test** set.
3. While either cohort is not yet full:
   - Add to train the unassigned sample farthest from the current train set.
   - Add to test the unassigned sample farthest from the current test set.
4. A sample claimed by one side is removed from the other side's candidates.

## Duplex vs. Kennard–Stone

|                   | [`KennardStoneSplit`](@ref)  | [`DuplexSplit`](@ref)               |
| ----------------- | ---------------------------- | ----------------------------------- |
| Train selection   | Maximin                      | Maximin                             |
| Test selection    | None (leftover)              | Maximin                             |
| Use when          | Only train coverage matters  | Both cohorts should cover the space |
| Exact split sizes | Yes                          | Yes                                 |
| Deterministic     | Yes                          | Yes                                 |

## Precomputed vs. lazy distances

|             | `DuplexSplit()`       | `DuplexSplit(; lazy = true)`      |
| ----------- | --------------------- | --------------------------------- |
| Peak memory | O(N²): full matrix    | O(N): no full matrix              |
| Speed       | Each distance once    | Distances recomputed when needed  |

Both select the same samples. Use `lazy = true` above N ≈ 8,000 × √(RAM in GB), about 32,000 samples with 16 GB; see
[Estimating memory use](@ref).

## API reference

- [`DuplexSplit`](@ref)
