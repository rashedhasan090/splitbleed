"""Catalog of ML stateful transformers, resamplers, splitters, CV calls, and aggregations."""

from __future__ import annotations

# Stateful transformers whose .fit() / .fit_transform() learns dataset-level parameters
# (means, variances, vocabularies, quantiles, principal components, feature scores, etc.).
STATEFUL_TRANSFORMERS: frozenset[str] = frozenset({
    # sklearn.preprocessing
    "StandardScaler",
    "MinMaxScaler",
    "MaxAbsScaler",
    "RobustScaler",
    "QuantileTransformer",
    "PowerTransformer",
    "KBinsDiscretizer",
    "OneHotEncoder",
    "OrdinalEncoder",
    "LabelEncoder",
    "MultiLabelBinarizer",
    "LabelBinarizer",
    "TargetEncoder",
    "SplineTransformer",
    # sklearn.impute
    "SimpleImputer",
    "KNNImputer",
    "IterativeImputer",
    "MissingIndicator",
    # sklearn.decomposition & manifold
    "PCA",
    "IncrementalPCA",
    "KernelPCA",
    "SparsePCA",
    "TruncatedSVD",
    "FastICA",
    "NMF",
    "FactorAnalysis",
    "DictionaryLearning",
    "LatentDirichletAllocation",
    # sklearn.feature_extraction
    "CountVectorizer",
    "TfidfVectorizer",
    "TfidfTransformer",
    "DictVectorizer",
    # sklearn.feature_selection
    "VarianceThreshold",
    "SelectKBest",
    "SelectPercentile",
    "SelectFpr",
    "SelectFdr",
    "SelectFwe",
    "GenericUnivariateSelect",
    "RFE",
    "RFECV",
    "SelectFromModel",
    "SequentialFeatureSelector",
    # sklearn.compose / pipeline (if fitted directly on full X before split)
    "ColumnTransformer",
    "Pipeline",
    "FeatureUnion",
    # category_encoders & third-party
    "LeaveOneOutEncoder",
    "WOEEncoder",
    "CatBoostEncoder",
    "MEstimateEncoder",
    "JamesSteinEncoder",
    "BinaryEncoder",
    "HelmertEncoder",
    # keras / text tokenizers
    "Tokenizer",
    "TextVectorization",
    "Normalization",
    "StringLookup",
    "IntegerLookup",
})

# Stateless / row-wise transforms that do NOT leak across rows.
STATELESS_TRANSFORMERS: frozenset[str] = frozenset({
    "Normalizer",
    "Binarizer",
    "FunctionTransformer",
    "PolynomialFeatures",
    "HashingVectorizer",
    "FeatureHasher",
})

# Imbalanced-learn and resampling classes whose .fit_resample() creates synthetic or
# duplicated rows; running before a split leaks samples directly into test/val folds.
RESAMPLERS: frozenset[str] = frozenset({
    "SMOTE",
    "SMOTENC",
    "SMOTEN",
    "ADASYN",
    "BorderlineSMOTE",
    "SVMSMOTE",
    "KMeansSMOTE",
    "RandomOverSampler",
    "RandomUnderSampler",
    "SMOTETomek",
    "SMOTEENN",
    "NearMiss",
    "TomekLinks",
    "EditedNearestNeighbours",
    "RepeatedEditedNearestNeighbours",
    "AllKNN",
    "CondensedNearestNeighbour",
    "OneSidedSelection",
    "NeighbourhoodCleaningRule",
    "InstanceHardnessThreshold",
    "ClusterCentroids",
})

# Functions that directly split arrays/dataframes/datasets into train and test/val.
DIRECT_SPLIT_FUNCTIONS: frozenset[str] = frozenset({
    "train_test_split",
    "random_split",
    "group_shuffle_split",
})

# Cross-validation splitter classes whose .split(X, ...) produces train/val fold indices.
CV_SPLITTER_CLASSES: frozenset[str] = frozenset({
    "KFold",
    "StratifiedKFold",
    "GroupKFold",
    "StratifiedGroupKFold",
    "RepeatedKFold",
    "RepeatedStratifiedKFold",
    "ShuffleSplit",
    "StratifiedShuffleSplit",
    "GroupShuffleSplit",
    "TimeSeriesSplit",
    "LeaveOneOut",
    "LeavePOut",
    "LeaveOneGroupOut",
    "LeavePGroupsOut",
    "PredefinedSplit",
})

# Cross-validation / hyperparameter search entry points that internally split X into folds.
CV_EVAL_FUNCTIONS: frozenset[str] = frozenset({
    "cross_val_score",
    "cross_validate",
    "cross_val_predict",
    "learning_curve",
    "validation_curve",
    "permutation_test_score",
})

CV_SEARCH_CLASSES: frozenset[str] = frozenset({
    "GridSearchCV",
    "RandomizedSearchCV",
    "HalvingGridSearchCV",
    "HalvingRandomSearchCV",
    "BayesSearchCV",
})

# Whole-dataset aggregation methods on pandas Series/DataFrame or numpy arrays.
AGG_METHODS: frozenset[str] = frozenset({
    "mean",
    "median",
    "std",
    "var",
    "min",
    "max",
    "quantile",
    "mode",
    "skew",
    "kurt",
    "rank",
    "qcut",
})

# Module-level aggregation functions (e.g., np.mean(X), pd.qcut(df["x"], 4)).
AGG_FUNCTIONS: frozenset[str] = frozenset({
    "mean",
    "nanmean",
    "median",
    "nanmedian",
    "std",
    "nanstd",
    "var",
    "nanvar",
    "min",
    "nanmin",
    "amin",
    "max",
    "nanmax",
    "amax",
    "percentile",
    "nanpercentile",
    "quantile",
    "nanquantile",
    "average",
    "qcut",
})

# Functional preprocessing helpers that compute whole-dataset statistics.
FUNCTIONAL_FIT_HELPERS: frozenset[str] = frozenset({
    "scale",
    "minmax_scale",
    "maxabs_scale",
    "robust_scale",
    "quantile_transform",
    "power_transform",
    "get_dummies",
})

# Methods that learn parameters from data.
FIT_METHODS: frozenset[str] = frozenset({
    "fit",
    "fit_transform",
    "fit_on_texts",
    "adapt",
})

RESAMPLE_METHODS: frozenset[str] = frozenset({
    "fit_resample",
    "fit_sample",
})
