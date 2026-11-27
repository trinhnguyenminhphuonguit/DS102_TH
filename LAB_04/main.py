import numpy as np
import cv2 as cv
import os
from tqdm import tqdm
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import precision_score, recall_score, f1_score

from svm_soft_margin import SVM

base_data_dir = os.path.join(os.path.dirname(__file__), "data", "chest_xray")

label = {
    "NORMAL": -1,
    "PNEUMONIA": 1
}

def format_data(split: str = "train"):
    X = []
    y = []

    for subfolder in label:
        folder = os.path.join(base_data_dir, split, subfolder)

        for image_filename in tqdm(
            sorted(os.listdir(folder)),
            desc=f"{split} - Reading images of label {subfolder}"
        ):
            image = cv.imread(
                os.path.join(folder, image_filename),
                cv.IMREAD_GRAYSCALE
            )

            if image is None:
                continue

            image = cv.resize(
                image, (512, 512),
                interpolation=cv.INTER_NEAREST
            )

            image = image.reshape(-1, )
            X.append(image)
            y.append(label[subfolder])

    X = np.stack(X).astype(np.float32)
    X /= 255
    y = np.stack(y)

    return X, y

if __name__ == "__main__":
    X_train, y_train = format_data(split="train")
    X_test, y_test = format_data(split="test")

    C = 1
    epochs = 5
    lr = 0.00001

    #assignment 3
    model = SVM(C=C, epochs=epochs, lr=lr)
    model.fit(X_train, y_train)
    metrics_3 = model.evaluate(X_test, y_test)

    print("\nAssignment 3 - NumPy ")

    for metric in metrics_3:
        print(f"\t{metric}: {metrics_3[metric]}")

    #assignment 4
    model_sklearn = SGDClassifier(
        loss="hinge",
        penalty="l2",
        alpha=1 / C,
        max_iter=epochs,
        learning_rate="constant",
        eta0=C * lr,
        shuffle=True,
        tol=None,
        random_state=42
    )

    model_sklearn.fit(X_train, y_train)
    y_hat = model_sklearn.predict(X_test)

    metrics_4 = {
        "precision": precision_score(y_test, y_hat, zero_division=0),
        "recall": recall_score(y_test, y_hat, zero_division=0),
        "f1": f1_score(y_test, y_hat, zero_division=0)
    }

    print("\nAssignment 4 - Scikit-learn")

    for metric in metrics_4:
        print(f"\t{metric}: {metrics_4[metric]}")


    # comparison
    print("\nComparison (Scikit-learn - NumPy)")

    for metric in metrics_3:
        print(f"\t{metric}: {metrics_4[metric] - metrics_3[metric]}")

