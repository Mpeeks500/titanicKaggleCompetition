from pathlib import Path
import pandas as pd
from dfExtractor import df_cleaner, extract_data, count_missing_values
from kNearestNeighbors import train_knn_model


def create_predictions_csv(model, csv_file="test.csv", prediction="Survived"):
	"""Predict from a CSV and save the original rows with a Prediction column.

	Returns the path to the generated CSV file.
	"""
	df = extract_data(csv_file)
	passenger_ids = df["PassengerId"].copy()
	cleaned_df = df_cleaner(df)
	predictions = model.predict(cleaned_df)
	df = pd.DataFrame({"PassengerId": passenger_ids, prediction: predictions})

	output_path = Path(csv_file).with_name(f"{Path(csv_file).stem}_predictions.csv")
	df.to_csv(output_path, index=False)
	return output_path
    

if __name__ == "__main__":
    df = extract_data()
    df = df_cleaner(df)
    knn_model = train_knn_model(df)
    predictions_csv_path = create_predictions_csv(knn_model)
    print(f"Predictions saved to: {predictions_csv_path}")