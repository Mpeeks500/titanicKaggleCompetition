from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def train_knn_model(df, target_column="Survived", n_neighbors=5):
	"""Fit and return a k-nearest neighbors classifier using a cleaned DataFrame."""
	if target_column not in df.columns:
		raise ValueError(f"DataFrame must contain the target column {target_column!r}")
	if df.empty:
		raise ValueError("Cannot train a model with an empty DataFrame")
	if not 1 <= n_neighbors <= len(df):
		raise ValueError("n_neighbors must be between 1 and the number of rows")

	X = df.drop(columns=[target_column])
	y = df[target_column]

	preprocessing = ColumnTransformer(
		[
			(
				"numeric",
				Pipeline(
					[
						("imputer", SimpleImputer(strategy="median")),
						("scaler", StandardScaler()),
					]
				),
				make_column_selector(dtype_include="number"),
			),
			(
				"categorical",
				Pipeline(
					[
						("imputer", SimpleImputer(strategy="most_frequent")),
						("encoder", OneHotEncoder(handle_unknown="ignore")),
					]
				),
				make_column_selector(dtype_exclude="number"),
			),
		]
	)
	model = Pipeline(
		[
			("preprocessing", preprocessing),
			("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
		]
	)
	model.fit(X, y)
	return model

if __name__ == "__main__":
    df = extract_data()
    df = df_cleaner(df)
    knn_model = train_knn_model(df)
    