```@meta
CurrentModule = DataSplits
```

# Venetian Blinds CV

**Venetian-blinds cross-validation** [naesUserfriendly02](@cite) assigns samples to folds in a round-robin pattern: the
1st sample goes to fold 1, the 2nd to fold 2, …, the k-th to fold k, the (k+1)-th back to fold 1, and so on. In
DataSplits, [`VenetianBlindsCV`](@ref) first sorts the samples by `target`, so each fold contains samples spread evenly
across the sorted range, like the slats of a venetian blind.

## How it works

```text
order = sortperm(target)          # rank samples by target value
for i, idx in enumerate(order):
    fold_test[mod1(i, k)] ← idx  # round-robin assignment
```

Each fold receives about N/k samples. There is no binning and no randomness; `shuffle = true` only breaks ties in
`target` at random.

To assign folds in the original sample order instead, pass `target = collect(1:numobs(data))`.

## VenetianBlindsCV vs. KFold vs. StratifiedKFold

|                             | [`KFold`](@ref)   | [`StratifiedKFold`](@ref)        | [`VenetianBlindsCV`](@ref)           |
| --------------------------- | ----------------- | -------------------------------- | ------------------------------------ |
| Assignment rule             | Contiguous blocks | Round-robin within classes/bins  | Round-robin on globally sorted order |
| Binning step                | None              | `bins` quantile bins (float y)   | None                                 |
| Requires `target =`         | No                | Optional (falls back to data)    | Optional (falls back to data)        |
| Fold spans full value range | No                | Approximately                    | Yes, by construction                 |
| Handles continuous targets  | n/a               | Via quantile bins                | Directly                             |

Use **VenetianBlindsCV** when you have a continuous target and want each fold to span the full response range without
choosing a number of quantile bins.

## API reference

- [`VenetianBlindsCV`](@ref)
