import numpy as np
from linear_regression import LinearRegression
import pandas as pd
from matplotlib import pyplot as plt
import seaborn as sns

def organize_data(data: pd.DataFrame):
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    X = np.array(X)
    y = np.array(y)

    return (X, y)

def convert_month2int(month: str) -> int:
    month_dict = {
        'jan': 1,
        'feb': 2,
        'mar': 3,
        'apr': 4,
        'may': 5,
        'jun': 6,
        'jul': 7,
        'aug': 8,
        'sep': 9,
        'oct': 10,
        'nov': 11,
        'dec': 12,
    }
    return month_dict[month]

def convert_day2int(day: str) -> int:
    day_dict = {
        'sun': 1,
        'mon': 2,
        'tue': 3,
        'wed': 4,
        'thu': 5,
        'fri': 6,
        'sat': 7,
    }
    return day_dict[day]

def preprocess_data( df: pd.DataFrame):
    df['month'] = df['month'].map(convert_month2int)
    df['day'] = df['day'].map(convert_day2int)

    continues_variables = ['FFMC', 'DMC', 'DC', 'ISI', 'temp', 'wind','RH', 'rain']
    for variable in continues_variables:
        df[variable] = (df[variable] - df[variable].mean()) / df[variable].std()

    selected_variables = ['X', 'Y', 'FFMC', 'DMC', 'DC', 'ISI', 'temp', 'RH', 'wind', 'rain', 'area']
    selected_X = df[selected_variables].to_numpy()
    corr = np.corrcoef(selected_X.T) # (D, N) => (D, D)
    sns.heatmap(corr, xticklabels = selected_variables, yticklabels=selected_variables)
    plt.show()
    return df


if __name__ == "__main__":
    data = pd.read_csv("data/forestfires.csv")
    data = preprocess_data(data)
    data = data.sample(frac=1, ignore_index=True)

    train_data = data.iloc[:414]
    test_data = data.iloc[414:]

    #Original
    X_train, y_train = organize_data(train_data)
    X_test, y_test = organize_data(test_data)

    lr_model_original = LinearRegression()
    lr_model_original.fit(X_train, y_train)

    y_predicted_original = lr_model_original.predict(X_test)
    rmse_original = lr_model_original.evaluate(y_test, y_predicted_original)

    print("The root mean squared error (original): ", rmse_original)

    #Sau khi drop DMC
    train_data_after_drop = train_data.drop(columns=['DMC'])
    test_data_after_drop = test_data.drop(columns=['DMC'])

    X_train, y_train = organize_data(train_data_after_drop)
    X_test, y_test = organize_data(test_data_after_drop)

    model_after_drop = LinearRegression()
    model_after_drop.fit(X_train, y_train)

    y_predicted_after_drop = model_after_drop.predict(X_test)
    rmse_after_drop = model_after_drop.evaluate(y_test, y_predicted_after_drop)

    print("The root mean squared error (after drop DMC): ",rmse_after_drop)

