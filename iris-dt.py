import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score,confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns


mlflow.set_tracking_uri("http://localhost:5000")

# load the dataset
iris = datasets.load_iris()
X = iris.data
y = iris.target

# split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# define the parameters for the Decision Tree model
max_depth =1 

# apply mlflow 

mlflow.set_experiment("iris-dt")

with mlflow.start_run():
    # create and train the Decision Tree model
    clf = DecisionTreeClassifier(max_depth=max_depth)
    clf.fit(X_train, y_train)

    # make predictions on the test set
    y_pred = clf.predict(X_test)

    # calculate accuracy and confusion matrix
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)

    # log parameters, metrics, and model to mlflow
    mlflow.log_param("max_depth", max_depth)
    mlflow.log_metric("accuracy", accuracy)
    mlflow.sklearn.log_model(clf, "model")

    # plot confusion matrix
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=iris.target_names, yticklabels=iris.target_names)
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    
    # save the confusion matrix plot
    plt.savefig("confusion_matrix.png")
    
    # log the confusion matrix plot to mlflow
    mlflow.log_artifact("confusion_matrix.png")  
    mlflow.log_arifacts(__file__)
    mlflow.log_model(clf, "decision_tree_model")
    mlflow.set_tag("model_type", "Decision Tree")
    mlflow.set_tag("dataset", "Iris")
    mlflow.set_tag("author", "Kislay Asthana")

    print('accuracy:', accuracy)

      
