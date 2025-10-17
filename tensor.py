from common import np, pd, plt, lay, tf


# Datasets
dftrain = pd.read_csv('https://storage.googleapis.com/tf-datasets/titanic/train.csv')
dfeval = pd.read_csv('https://storage.googleapis.com/tf-datasets/titanic/eval.csv')

# print(dftrain.head())
y_train = dftrain.pop('survived')
y_eval = dfeval.pop('survived')
# print(dftrain.loc[dftrain.shape[0]-1])


'''
#people who survived
plt.hist(dftrain.survived, bins=20)
plt.xlabel('Survived?')
plt.ylabel('Frequency')

#sex of survivors
dftrain.groupby('sex').survived.mean().plot(kind='bar')


#plt.show()
'''
