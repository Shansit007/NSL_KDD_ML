import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# STEP 1: Load Dataset

columns = [
    'duration','protocol_type','service','flag','src_bytes','dst_bytes',
    'land','wrong_fragment','urgent','hot','num_failed_logins','logged_in',
    'num_compromised','root_shell','su_attempted','num_root',
    'num_file_creations','num_shells','num_access_files','num_outbound_cmds',
    'is_host_login','is_guest_login','count','srv_count','serror_rate',
    'srv_serror_rate','rerror_rate','srv_rerror_rate','same_srv_rate',
    'diff_srv_rate','srv_diff_host_rate','dst_host_count',
    'dst_host_srv_count','dst_host_same_srv_rate',
    'dst_host_diff_srv_rate','dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate','dst_host_serror_rate',
    'dst_host_srv_serror_rate','dst_host_rerror_rate',
    'dst_host_srv_rerror_rate','label','difficulty'
]

data = pd.read_csv("KDDTrain+.txt", names=columns)

print("Dataset Loaded Successfully")
print(data.head())


# STEP 2: Encode Categorical Data

encoder = LabelEncoder()
for col in data.select_dtypes(include=['object']).columns:
    data[col] = encoder.fit_transform(data[col])


# STEP 3: Split Dataset

X = data.drop(['label', 'difficulty'], axis=1)
y = data['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)


# STEP 4: Feature Scaling

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# STEP 5: Apply ML Algorithms

# 1. Logistic Regression
#lr = LogisticRegression(max_iter=2000)
lr = LogisticRegression(max_iter=3000, C=0.5)
lr.fit(X_train, y_train)
lr_acc = accuracy_score(y_test, lr.predict(X_test))

# 2. SVM (Fast Linear Kernel)
#svm = SVC(kernel='linear')
svm = SVC(kernel='rbf', C=1.0, gamma='scale')
svm.fit(X_train, y_train)
svm_acc = accuracy_score(y_test, svm.predict(X_test))

# 3. Decision Tree
#dt = DecisionTreeClassifier(random_state=42)
dt = DecisionTreeClassifier(max_depth=10)
dt.fit(X_train, y_train)
dt_acc = accuracy_score(y_test, dt.predict(X_test))

# 4. Random Forest (Optimized)
#rf = RandomForestClassifier(n_estimators=50, random_state=42)
rf = RandomForestClassifier(n_estimators=150, max_depth=12)
rf.fit(X_train, y_train)
rf_acc = accuracy_score(y_test, rf.predict(X_test))


# STEP 6: Display Results

print("\nAccuracy Results:")
print("Logistic Regression:", lr_acc)
print("SVM:", svm_acc)
print("Decision Tree:", dt_acc)
print("Random Forest:", rf_acc)

# STEP 7: Graph Visualization

algorithms = ['Logistic Regression', 'SVM', 'Decision Tree', 'Random Forest']
accuracies = [lr_acc, svm_acc, dt_acc, rf_acc]

plt.figure(figsize=(8, 5))
plt.bar(algorithms, accuracies)
plt.xlabel("Algorithms")
plt.ylabel("Accuracy")
plt.title("ML Algorithm Comparison on NSL-KDD Dataset")
plt.ylim(0, 1)
plt.show()

models = {
    "Logistic Regression": lr,
    "SVM": svm,
    "Decision Tree": dt,
    "Random Forest": rf
}

for name, model in models.items():
    pred = model.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    
    ConfusionMatrixDisplay(cm).plot()
    plt.title(name + " Confusion Matrix")
    plt.show()
