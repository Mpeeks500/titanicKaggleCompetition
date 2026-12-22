import pandas as pd


def extract_data(file_path="train.csv"):
	"""Load train.csv into a pandas DataFrame and return it."""
	return pd.read_csv(file_path)

def count_missing_values(df):
    """Count the number of missing values in each column of the DataFrame."""
    return df.isnull().sum()

def df_cleaner(df):
    """Clean the DataFrame by dropping unnecessary columns and filling missing values."""
    """Chose to leave null ages as they may be useful for analysis."""
    df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'])
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    return df

if __name__ == "__main__":
    df = extract_data()
    df = df_cleaner(df)
    print(df.head(5))
    print(len(df))
    print(count_missing_values(df))