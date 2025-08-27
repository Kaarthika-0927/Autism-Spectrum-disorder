import tkinter as tk
from tkinter import filedialog, messagebox, Toplevel
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from keras.models import Sequential
from keras.layers import Dense, Dropout

# GUI Setup
root = tk.Tk()
root.title("Autism Severity Predictor")
root.geometry("700x500")
root.configure(bg='#F5F5DC')

title_label = tk.Label(root, text="Autism Detection & Severity Analysis", font=("Arial", 16, "bold"), bg='#4682B4', fg='white')
title_label.pack(pady=10, fill=tk.X)

data = None
model = None
scaler = StandardScaler()

# Upload File
def upload_file():
    global data
    file_path = filedialog.askopenfilename(filetypes=[("Excel Files", "*.xlsx")])
    if file_path:
        data = pd.read_excel(file_path, engine='openpyxl')
        messagebox.showinfo("Success", "Dataset Loaded Successfully")
        show_autism_distribution()

# Autism Count Graph
def show_autism_distribution():
    global data
    if 'Autism' not in data.columns:
        messagebox.showerror("Error", "No 'Autism' column found!")
        return

    plt.figure(figsize=(5, 4))
    sns.countplot(x=data['Autism'])
    plt.title("Autism vs Non-Autism Cases")
    plt.xlabel("Autism (No = 0, Yes = 1)")
    plt.ylabel("Count")
    plt.show()

# Preprocessing Data
def preprocess_data():
    global data, scaler
    
    if data is None:
        messagebox.showerror("Error", "Upload dataset first!")
        return

    # Apply Label Encoding
    data['Gender'] = data['Gender'].map({'Male': 0, 'Female': 1})
    data['Autism'] = data['Autism'].map({'No': 0, 'Yes': 1})
    
    severity_map = {'Mild': 0, 'Moderate': 1, 'Severe': 2}
    
    if 'Severity' in data.columns:
        data['Severity'] = data['Severity'].map(severity_map)
    else:
        messagebox.showerror("Error", "Severity column is missing!")
        return

    # Save processed data separately
    data.to_csv("processed_data.csv", index=False)
    
    messagebox.showinfo("Success", "Data Preprocessed Successfully! Now Train the Model.")

# Train Model
def train_model():
    global data, model, scaler
    
    if data is None:
        messagebox.showerror("Error", "Preprocess data first!")
        return

    # Load preprocessed data
    data = pd.read_csv("processed_data.csv")

    X = data.drop(columns=['Severity'])
    y = data['Severity']
    
    X = scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = Sequential([
        Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.3),
        Dense(3, activation='softmax')
    ])
    
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    history = model.fit(X_train, y_train, epochs=15, batch_size=16, verbose=0, validation_data=(X_test, y_test))
    
    messagebox.showinfo("Training Complete", "Model Trained Successfully! Now Test the Model.")
    show_severity_distribution()
    plot_training(history)

# Show Severity Levels
def show_severity_distribution():
    global data
    if data is None:
        return
    
    severity_counts = data['Severity'].value_counts().sort_index()
    severity_labels = ['Mild', 'Moderate', 'Severe']
    severity_text = "\n".join([f"{severity_labels[i]}: {severity_counts.get(i, 0)} cases" for i in range(3)])

    severity_window = Toplevel(root)
    severity_window.title("Severity Distribution")
    severity_window.geometry("300x200")
    
    label = tk.Label(severity_window, text="Severity Levels", font=("Arial", 14, "bold"))
    label.pack(pady=10)

    severity_label = tk.Label(severity_window, text=severity_text, font=("Arial", 12), bg='white', relief="solid", padx=10, pady=10)
    severity_label.pack(pady=10)

    plt.figure(figsize=(5, 4))
    sns.countplot(x=data['Severity'])
    plt.xticks(ticks=[0, 1, 2], labels=severity_labels)
    plt.title("Mild, Moderate, Severe Cases")
    plt.xlabel("Severity Level")
    plt.ylabel("Count")
    plt.show()

# Training Graph
def plot_training(history):
    plt.figure(figsize=(8, 5))
    plt.plot(history.history['accuracy'], label='Train Accuracy', color='blue')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy', color='green')
    plt.title('Model Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.show()

# Test Model (Includes Treatments)
def test_model():
    global model, scaler

    if model is None:
        messagebox.showerror("Error", "Train the model first!")
        return

    file_path = filedialog.askopenfilename(filetypes=[("Excel Files", "*.xlsx")])
    if not file_path:
        return

    test_data = pd.read_excel(file_path, engine='openpyxl')
    
    if 'Severity' in test_data.columns:
        test_data = test_data.drop(columns=['Severity'])

    test_data['Gender'] = test_data['Gender'].map({'Male': 0, 'Female': 1})
    test_data['Autism'] = test_data['Autism'].map({'No': 0, 'Yes': 1})

    X_test = scaler.transform(test_data)

    predictions = model.predict(X_test)
    predicted_severity = np.argmax(predictions, axis=1)

    severity_counts = {0: "Mild", 1: "Moderate", 2: "Severe"}
    severity_results = [severity_counts[p] for p in predicted_severity]
    
    result_text = f"Mild: {severity_results.count('Mild')}\nModerate: {severity_results.count('Moderate')}\nSevere: {severity_results.count('Severe')}"

    # Treatment Recommendations
    treatments = {
        "Mild": "Early behavioral therapy & speech therapy.",
        "Moderate": "Special education programs & social skills training.",
        "Severe": "Intensive therapy, medical intervention, and caregiver support."
    }

    treatment_text = "\n".join([f"{key}: {treatments[key]}" for key in set(severity_results)])
    
    messagebox.showinfo("Test Results", result_text)
    messagebox.showinfo("Treatment Suggestions", f"Recommended Treatments:\n{treatment_text}")

# Buttons
upload_btn = tk.Button(root, text="Upload Dataset", font=("Arial", 12), bg='#FFD700', command=upload_file)
upload_btn.pack(pady=5)

preprocess_btn = tk.Button(root, text="Preprocess Data", font=("Arial", 12), bg='#FFA07A', command=preprocess_data)
preprocess_btn.pack(pady=5)

train_btn = tk.Button(root, text="Train Model", font=("Arial", 12), bg='#98FB98', command=train_model)
train_btn.pack(pady=5)

test_btn = tk.Button(root, text="Test Model", font=("Arial", 12), bg='#ADD8E6', command=test_model)
test_btn.pack(pady=5)

root.mainloop()