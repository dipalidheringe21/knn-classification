# K-Nearest Neighbors (KNN) Classification

## Objective

The objective of this project is to understand and implement the K-Nearest Neighbors (KNN) algorithm for a classification problem using the Iris dataset. The model is trained, evaluated, and visualized to understand how KNN works.

---

## Tools & Libraries Used

- Python
- Scikit-learn
- NumPy
- Matplotlib

---

## Dataset

- **Dataset:** Iris Dataset
- **Number of Samples:** 150
- **Number of Features:** 4
- **Target Classes:** 3 (Setosa, Versicolor, Virginica)

---

## Steps Performed

1. Imported the required libraries.
2. Loaded the Iris dataset.
3. Selected the first two features for visualization.
4. Split the dataset into training and testing sets.
5. Normalized the features using `StandardScaler`.
6. Trained the KNN classifier using different values of K.
7. Compared the accuracy for different K values.
8. Selected K = 5 as the final model.
9. Evaluated the model using Accuracy Score and Confusion Matrix.
10. Visualized the Accuracy vs K graph.
11. Visualized the Decision Boundary.

---

## Results

### Accuracy

The model achieved approximately **97% accuracy** on the test dataset.

### Confusion Matrix

The confusion matrix was used to compare the actual and predicted class labels and showed that most samples were classified correctly.

---

## Visualizations

### Accuracy vs K

The graph shows how the accuracy changes with different values of K.

![Accuracy vs K](images/accuracy_vs_k.png)

---

### Confusion Matrix

The confusion matrix provides a summary of correct and incorrect predictions.

![Confusion Matrix](images/confusion_matrix.png)

---

### Decision Boundary

The decision boundary visualization illustrates how the KNN algorithm separates different classes based on the selected features.

![Decision Boundary](images/decision_boundary.png)

---

## Observation

- Feature normalization improved the performance of the KNN model.
- Different values of K produced different accuracy scores.
- K = 5 provided a good balance between underfitting and overfitting.
- The confusion matrix showed that the model classified most samples correctly.
- The decision boundary clearly demonstrated how KNN separates the three Iris flower classes.

---

## Project Structure

```
knn-classification/
│── knn_classification.py
│── README.md
└── images/
    ├── accuracy_vs_k.png
    ├── confusion_matrix.png
    └── decision_boundary.png
```

---

## Conclusion

This project demonstrates the implementation of the K-Nearest Neighbors (KNN) algorithm for a classification task. The Iris dataset was successfully classified with high accuracy, and visualizations helped in understanding the effect of different values of K and the working of the KNN classifier.