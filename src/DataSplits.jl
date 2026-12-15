module DataSplits

include("utils.jl")
include("EmpiricalMahalanobis.jl")
include("AbstractDistances.jl")
include("validation.jl")
include("core.jl")
include("strategies/random.jl")
include("strategies/Duplex.jl")
include("strategies/KennardStone.jl")
include("strategies/OnionPartition.jl")
include("strategies/Onion.jl")
include("strategies/XYOnion.jl")
include("strategies/SPXY.jl")
include("strategies/MoraisLimaMartinSplit.jl")
include("strategies/OptiSim.jl")
include("strategies/MinimumDissimilarity.jl")
include("strategies/MaximumDissimilarity.jl")
include("strategies/GroupShuffleSplit.jl")
include("strategies/GroupStratifiedSplit.jl")
include("strategies/GroupSizeSplit.jl")
include("clustering/SphereExclusion.jl")
include("strategies/TargetProperty.jl")
include("strategies/TimeSplit.jl")
include("strategies/GroupKFold.jl")
include("strategies/KFold.jl")
include("strategies/LeavePOut.jl")
include("strategies/LeavePGroupsOut.jl")
include("strategies/StratifiedKFold.jl")
include("strategies/ShuffleSplit.jl")
include("strategies/StratifiedShuffleSplit.jl")
include("strategies/PredefinedSplit.jl")
include("strategies/BootstrapSplit.jl")
include("strategies/BlockedCV.jl")
include("strategies/RepeatedKFold.jl")
include("strategies/RepeatedGroupKFold.jl")
include("strategies/GroupBootstrapSplit.jl")
include("strategies/RepeatedStratifiedKFold.jl")
include("strategies/TimeSeriesSplit.jl")
include("strategies/RepeatedTimeSplit.jl")
include("strategies/StratifiedGroupKFold.jl")
include("strategies/NestedCV.jl")
include("strategies/PurgedKFold.jl")
include("strategies/CombinatorialPurgedKFold.jl")
include("strategies/GroupShuffleSplitCV.jl")
include("strategies/VenetianBlindsCV.jl")
include("strategies/FieldStrengthSplit.jl")
include("strategies/SpectralSplit.jl")
include("strategies/PuchweinSplit.jl")
include("strategies/MinDistanceSplit.jl")


# Core API
export partition
export AbstractSplitResult, AbstractSplitStrategy, AbstractCVStrategy
export AbstractResamplingCVStrategy
export splitdata, splitview
export trainview, testview, valview
export traindata, testdata, valdata
export trainindices, testindices, valindices, folds, rowpairs

# Trait interface (for custom strategy authors)
export consumes, fallback_from_data

# Distance-based strategies
export KennardStoneSplit, CADEXSplit
export DuplexSplit
export MoraisLimaMartinSplit
export SPXYSplit, MDKSSplit
export XYOnionSplit
export OnionSplit
export OptiSimSplit
export MinimumDissimilaritySplit
export MaximumDissimilaritySplit
export FieldStrengthSplit
export SpectralSplit
export PuchweinSplit
export MinDistanceSplit
export EmpiricalMahalanobis

# Random
export RandomSplit

# Group-aware
export GroupShuffleSplit, GroupStratifiedSplit
export GroupSizeSplit

# Cross-validation
export GroupKFold,
    KFold, LeavePOut, LeaveOneOut, LeavePGroupsOut, LeaveOneGroupOut, TimeSeriesSplit
export StratifiedKFold, StratifiedGroupKFold
export ShuffleSplit, StratifiedShuffleSplit, GroupShuffleSplitCV
export PredefinedSplit
export BootstrapSplit
export GroupBootstrapSplit, RepeatedGroupKFold
export NestedCV, NestedFold, innerfolds
export BlockedCV, PurgedKFold
export RepeatedTimeSplit
export CombinatorialPurgedKFold
export VenetianBlindsCV
export RepeatedKFold, RepeatedStratifiedKFold

# Target / time property
export TargetPropertySplit, TargetPropertyHigh, TargetPropertyLow
export TimeSplit, TimeSplitOldest, TimeSplitNewest

# Clustering utility
export sphere_exclusion

# Exceptions
export SplitInputError, SplitParameterError, SplitNotImplementedError

# Result types (for dispatch on custom splitdata methods)
export TrainTestSplit, TrainValTestSplit, CrossValidationSplit, TrainTestDiscardSplit
export discardedindices

end
