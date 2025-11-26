from common import np, pd, plt, lay, tf
#Used to split database into training and test dataset
from sklearn.model_selection import train_test_split


df = pd.read_csv("titanic.csv")

# Split into train and test (80% train, 20% test for example)
df_train, df_test = train_test_split(df, test_size=0.2, random_state=42)
#Datasets

#print(dftrain.head())
y_train = df_train.pop('Survived')
y_test = df_test.pop('Survived')
