#!/usr/bin/env python
# coding: utf-8

# In[1]:


pip install pandas numpy matplotlib seaborn scikit-learn joblib


# In[4]:


# ==========================================================
# SMART CAREER, COURSE & COLLEGE RECOMMENDATION SYSTEM
# ==========================================================
# Machine Learning Algorithm: Random Forest
# Dataset: 100,000 Records
# NLP: Not Used
# ==========================================================


# CELL 1: IMPORT LIBRARIES
#"In this cell, we import the necessary Python libraries for data handling, visualization, preprocessing and machine learning."

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


# CELL 2: LOAD DATASET
#"In this cell, we load our dataset containing 100,000 records using Pandas."

df = pd.read_csv("Smart_Career_Complete_Dataset_100k.csv")

print("Dataset Loaded Successfully")

print("\nDataset Shape:", df.shape)

print("\nFirst Five Records:")
print(df.head())


# CELL 3: DATASET INFORMATION
#"In this cell, we check the dataset information, missing values, duplicate records and statistical details."

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nStatistical Analysis:")
print(df.describe())


# CELL 4: CAREER FIELD DISTRIBUTION
#"In this cell, we analyze and visualize the distribution of different career fields using a bar graph."

print("\nCareer Field Distribution:")

print(df["Recommended_Field"].value_counts())

plt.figure(figsize=(12, 6))

df["Recommended_Field"].value_counts().plot(kind="bar")

plt.title("Career Field Distribution")

plt.xlabel("Career Fields")

plt.ylabel("Number of Students")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()


# CELL 5: FEATURE SELECTION
#"In this cell, we separate the input features (X) and target variable (y)."

X = df[
    [
        "Stream",
        "Marks_Percentage",
        "Biology",
        "Mathematics",
        "Computer_Skills",
        "Communication",
        "Creativity",
        "Problem_Solving",
        "Helping_Interest",
        "Business_Interest",
        "Law_Interest",
        "Design_Interest",
        "Agriculture_Interest"
    ]
]

y = df["Recommended_Field"]

print("\nFeatures Shape:", X.shape)

print("Target Shape:", y.shape)


# CELL 6: TRAIN TEST SPLIT
#"In this cell, we split the dataset into 80% training data and 20% testing data."

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Data:", X_train.shape)

print("Testing Data:", X_test.shape)


# CELL 7: ENCODING
#"In this cell, we use OneHotEncoder to convert categorical data into numerical format."

preprocessor = ColumnTransformer(
    transformers=[
        (
            "stream",
            OneHotEncoder(handle_unknown="ignore"),
            ["Stream"]
        )
    ],
    remainder="passthrough"
)


# CELL 8: MODEL BUILDING
#"In this cell, we build a Machine Learning pipeline using the Random Forest Classifier."

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])


# CELL 9: MODEL TRAINING
#"In this cell, we train our Random Forest model using the training dataset."

print("\nModel Training Started...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")


# CELL 10: MODEL PREDICTION
#"In this cell, our trained model predicts career fields using the testing data."

y_pred = model.predict(X_test)

print("\nPredictions:")
print(y_pred[:10])


# CELL 11: MODEL EVALUATION
#"In this cell, we evaluate model performance using accuracy score and classification report."

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)

print("\nClassification Report:")

print(classification_report(y_test, y_pred))


# CELL 12: CONFUSION MATRIX
#"In this cell, we compare actual and predicted values using a confusion matrix."

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(12, 8))

sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")

plt.title("Confusion Matrix")

plt.xlabel("Predicted")

plt.ylabel("Actual")

plt.tight_layout()

plt.show()


# CELL 13: SAVE MODEL
#"In this cell, we save our trained model using Joblib for future use."

joblib.dump(model, "career_model.pkl")

print("\nModel Saved Successfully!")


# CELL 14: LOAD MODEL
#"In this cell, we load the previously saved model using Joblib."

loaded_model = joblib.load("career_model.pkl")

print("Model Loaded Successfully!")


# CELL 15: STUDENT INPUT
#"In this cell, we collect student information, marks, skills and interests."

print("\n===================================")

print("STUDENT INFORMATION")

print("===================================")

student_name = input("Enter Student Name: ")

stream = input("Enter +2 Stream (Science/Commerce/Humanities): ")

marks = float(input("Enter +2 Marks: "))

biology = int(input("Biology Skills (1-5): "))

maths = int(input("Mathematics Skills (1-5): "))

computer = int(input("Computer Skills (1-5): "))

communication = int(input("Communication Skills (1-5): "))

creativity = int(input("Creativity (1-5): "))

problem_solving = int(input("Problem Solving (1-5): "))

helping = int(input("Helping Interest (1-5): "))

business = int(input("Business Interest (1-5): "))

law = int(input("Law Interest (1-5): "))

design = int(input("Design Interest (1-5): "))

agriculture = int(input("Agriculture Interest (1-5): "))


# CELL 16: CREATE STUDENT DATAFRAME
#"In this cell, we convert the collected student information into a Pandas DataFrame."

student = pd.DataFrame({

    "Stream": [stream],

    "Marks_Percentage": [marks],

    "Biology": [biology],

    "Mathematics": [maths],

    "Computer_Skills": [computer],

    "Communication": [communication],

    "Creativity": [creativity],

    "Problem_Solving": [problem_solving],

    "Helping_Interest": [helping],

    "Business_Interest": [business],

    "Law_Interest": [law],

    "Design_Interest": [design],

    "Agriculture_Interest": [agriculture]

})


# CELL 17: CAREER RECOMMENDATION
#"In this cell, our model predicts career probabilities and displays the top five career recommendations."

probabilities = loaded_model.predict_proba(student)[0]

classes = loaded_model.classes_

top_indices = np.argsort(probabilities)[::-1][:5]

top_fields = [classes[i] for i in top_indices[:3]]

print("\n===================================")

print("TOP 5 CAREER RECOMMENDATIONS")

print("===================================")

for i in top_indices:

    print(
        classes[i],
        ":",
        round(probabilities[i] * 100, 2),
        "%"
    )


# CELL 18: COURSE AND COLLEGE DATA
#"In this cell, we select the required course and college information from our dataset. We also remove duplicate records."

course_data = df[
    [
        "Field",
        "Course",
        "Eligible_Stream",
        "Minimum_Marks_Illustrative",
        "Annual_Fee_INR_Illustrative",
        "College_Name",
        "District",
        "College_Type",
        "Entrance_or_Admission"
    ]
].drop_duplicates()


# CELL 19: COURSE RECOMMENDATION
#"In this cell, the system filters courses based on the top three recommended career fields and displays the suitable courses."

recommended_courses = course_data[
    course_data["Field"].isin(top_fields)
]

print("\n===================================")

print("RECOMMENDED COURSES")

print("===================================")

print(
    recommended_courses[
        ["Field", "Course"]
    ].drop_duplicates().to_string(index=False)
)


# CELL 20: STUDENT BUDGET AND PREFERENCE
#The system collects the student's budget, preferred district, and college type.

print("\n===================================")

print("COLLEGE PREFERENCES")

print("===================================")

budget = float(input("Enter Maximum Annual Fees Budget: "))

district = input("Enter Preferred District (or Any): ")

college_type = input("Government / Private / Any: ")


# CELL 21: COLLEGE RECOMMENDATION
#The system filters colleges based on the student's budget, stream, marks, district, and college type.

filtered_colleges = recommended_courses[

    (recommended_courses["Annual_Fee_INR_Illustrative"] <= budget) &

    (
        (recommended_courses["Eligible_Stream"] == stream) |
        (recommended_courses["Eligible_Stream"] == "Any")
    ) &

    (recommended_courses["Minimum_Marks_Illustrative"] <= marks)

]


if district.lower() != "any":

    filtered_colleges = filtered_colleges[
        filtered_colleges["District"].str.lower() == district.lower()
    ]


if college_type.lower() != "any":

    filtered_colleges = filtered_colleges[
        filtered_colleges["College_Type"].str.lower() == college_type.lower()
    ]


# CELL 22: FINAL COLLEGE DETAILS
#The system displays suitable colleges with course, college name, district, fees, and admission details.

print("\n===================================")

print("RECOMMENDED COLLEGES")

print("===================================")

if filtered_colleges.empty:

    print("No colleges found for the selected preferences.")

else:

    print(
        filtered_colleges[
            [
                "Course",
                "College_Name",
                "District",
                "College_Type",
                "Annual_Fee_INR_Illustrative",
                "Entrance_or_Admission"
            ]
        ].to_string(index=False)
    )


# CELL 23: FINAL RECOMMENDATION
#The system displays the student's details, recommended career fields, courses, and colleges in a final report.

print("\n===================================")

print("FINAL CAREER RECOMMENDATION REPORT")

print("===================================")

print("Student Name:", student_name)

print("Plus Two Stream:", stream)

print("Plus Two Marks:", marks)

print("\nRecommended Career Fields:")

for field in top_fields:

    print("-", field)


print("\nRecommended Courses:")

for course in recommended_courses["Course"].unique():

    print("-", course)


print("\nRecommended Colleges:")

for college in filtered_colleges["College_Name"].unique():

    print("-", college)


print("\n===================================")

print("RECOMMENDATION COMPLETED")

print("===================================")


# CELL 24: SAVE FINAL RECOMMENDATIONS
#The system saves the recommended college details into a CSV file named student_recommendations.csv

filtered_colleges.to_csv(
    "student_recommendations.csv",
    index=False
)

print("\nRecommendation CSV Saved Successfully!")


# In[6]:


get_ipython().system('pip install gradio')


# In[7]:


# ======================================================
# 🌈 SMART CAREER, COURSE & COLLEGE RECOMMENDATION
# ======================================================

# 1. IMPORT LIBRARIES
#Gradio – Interface creation. Pandas – Dataset handling. NumPy – Numerical operations.Joblib – Model loading.

import gradio as gr
import pandas as pd
import numpy as np
import joblib


# 2. LOAD MODEL AND DATASET
# Loads the trained machine learning model and the 100,000-record dataset

model = joblib.load("career_model.pkl")

df = pd.read_csv("Smart_Career_Complete_Dataset_100k.csv")

print("✅ Model and Dataset Loaded Successfully!")
print("📊 Total Records:", len(df))


# 3. DATA PREPROCESSING
# Converts marks and fees into numeric format, selects required columns, and removes duplicates.

df["Minimum_Marks_Illustrative"] = pd.to_numeric(
    df["Minimum_Marks_Illustrative"], errors="coerce"
)

df["Annual_Fee_INR_Illustrative"] = pd.to_numeric(
    df["Annual_Fee_INR_Illustrative"], errors="coerce"
)

course_data = df[[
    "Field", "Course", "Eligible_Stream",
    "Minimum_Marks_Illustrative",
    "Annual_Fee_INR_Illustrative",
    "College_Name", "District", "College_Type",
    "Entrance_or_Admission"
]].drop_duplicates()


# 4. CAREER RECOMMENDATION FUNCTION
#Defines a function to recommend suitable careers, courses, and colleges based on student details.

def recommend_career(
    name, stream, marks, biology, maths, computer,
    communication, creativity, problem, helping,
    business, law, design, agriculture, budget,
    district, college_type
):

    # INPUT VALIDATION
   # Checks whether the student has entered valid details.

    if not name or not name.strip():
        return "⚠️ Please enter student name."

    if stream is None or marks is None or budget is None:
        return "⚠️ Please fill all required details."

    if not 0 <= marks <= 100:
        return "⚠️ Marks must be between 0 and 100."

    if budget < 0:
        return "⚠️ Budget cannot be negative."


    # STUDENT DATA
    #Converts student skills, interests, marks, and stream into a DataFrame.

    student = pd.DataFrame([{
        "Stream": stream,
        "Marks_Percentage": marks,
        "Biology": biology,
        "Mathematics": maths,
        "Computer_Skills": computer,
        "Communication": communication,
        "Creativity": creativity,
        "Problem_Solving": problem,
        "Helping_Interest": helping,
        "Business_Interest": business,
        "Law_Interest": law,
        "Design_Interest": design,
        "Agriculture_Interest": agriculture
    }])


    # CAREER PREDICTION
    #Uses the trained Random Forest model to predict career probabilities and selects the top five careers.

    probabilities = model.predict_proba(student)[0]

    classes = model.named_steps["classifier"].classes_

    top = np.argsort(probabilities)[::-1][:5]

    top_fields = classes[top[:3]]


    # STUDENT REPORT
    #Creates a report containing student details and career recommendations.

    result = f"""
🌟 SMART CAREER RECOMMENDATION REPORT
{'='*50}

👤 Student Name: {name}
🎓 Plus Two Stream: {stream}
📊 Plus Two Marks: {marks}%

🏆 TOP 5 CAREER RECOMMENDATIONS
{'-'*45}
"""

    for rank, i in enumerate(top, 1):
        result += (
            f"\n{rank}. 🌟 {classes[i]} : "
            f"{probabilities[i]*100:.2f}%"
        )


    # COURSE RECOMMENDATION
    #Filters suitable courses based on the top three recommended career fields.

    courses = course_data[
        course_data["Field"].isin(top_fields)
    ]

    result += "\n\n📚 RECOMMENDED COURSES\n"
    result += "-"*45 + "\n"

    if courses.empty:
        result += "❌ No matching courses found."

    else:
        result += courses[
            ["Field", "Course"]
        ].drop_duplicates().to_string(index=False)


    # COLLEGE FILTERING
    #Filters colleges based on student budget, marks, and eligible stream.

    colleges = courses[
        (courses["Annual_Fee_INR_Illustrative"] <= budget) &
        (courses["Minimum_Marks_Illustrative"] <= marks) &
        (
            courses["Eligible_Stream"].fillna("").str.lower().isin(
                [stream.lower(), "any"]
            )
        )
    ]


    # DISTRICT FILTER
    #Filters colleges according to the student's preferred district.

    if district and district != "Any":

        colleges = colleges[
            colleges["District"].fillna("").str.lower()
            == district.lower()
        ]


    # COLLEGE TYPE FILTER
    #Filters colleges based on Government or Private preference.

    if college_type and college_type != "Any":

        colleges = colleges[
            colleges["College_Type"].fillna("").str.lower()
            == college_type.lower()
        ]


    # COLLEGE RECOMMENDATION
    #Displays matching college names, courses, fees, districts, and admission details

    result += "\n\n🏫 RECOMMENDED COLLEGES\n"
    result += "-"*45 + "\n"

    details = [
        "Course",
        "College_Name",
        "District",
        "College_Type",
        "Annual_Fee_INR_Illustrative",
        "Entrance_or_Admission"
    ]

    if colleges.empty:

        result += "❌ No matching colleges found."

    else:

        result += colleges[
            details
        ].drop_duplicates().to_string(index=False)


    # SAVE RESULTS
    #Saves the recommended college details into a CSV file.

    colleges.to_csv(
        "student_recommendations.csv",
        index=False
    )

    result += "\n\n" + "="*50
    result += "\n🎉 RECOMMENDATION COMPLETED!"
    result += "\n✅ Results Saved Successfully!"

    return result


# 5. GRADIO INPUT COMPONENTS
#Creates input fields for student name, stream, and marks.

inputs = [

    gr.Textbox(
        label="👤 Student Name",
        placeholder="✨ Enter your name"
    ),

    gr.Dropdown(
        ["Science", "Commerce", "Humanities"],
        label="🎓 Plus Two Stream"
    ),

    gr.Number(
        label="📊 Plus Two Marks Percentage",
        minimum=0,
        maximum=100
    )
]


# SKILLS AND INTERESTS
#Creates sliders to collect student skills and interests.

skill_labels = [
    "🧬 Biology Skills",
    "➗ Mathematics Skills",
    "💻 Computer Skills",
    "🗣️ Communication Skills",
    "🎨 Creativity",
    "🧠 Problem Solving",
    "❤️ Helping Interest",
    "💼 Business Interest",
    "⚖️ Law Interest",
    "🖌️ Design Interest",
    "🌱 Agriculture Interest"
]

inputs += [
    gr.Slider(
        minimum=1,
        maximum=5,
        step=1,
        value=3,
        label=label
    )
    for label in skill_labels
]


# BUDGET AND COLLEGE PREFERENCES
#Creates input options for budget, district, and college type.

inputs += [

    gr.Number(
        label="💰 Maximum Annual Fees Budget (INR)",
        minimum=0
    ),

    gr.Dropdown(
        ["Any"] + sorted(
            df["District"].dropna().unique().tolist()
        ),
        label="📍 Preferred District",
        value="Any"
    ),

    gr.Dropdown(
        ["Any", "Government", "Private"],
        label="🏛️ College Type",
        value="Any"
    )
]


# 6. CREATE GRADIO INTERFACE
#Connects the recommendation function with the input and output components.

interface = gr.Interface(

    fn=recommend_career,

    inputs=inputs,

    outputs=gr.Textbox(
        label="🎯 Career, Course and College Recommendations",
        lines=30
    ),

    title="🌈 SMART CAREER, COURSE & COLLEGE RECOMMENDATION SYSTEM 🚀",

    description="""

    💜 DISCOVER YOUR FUTURE CAREER!

    🎓 Enter your Plus Two details

    🧠 Share your skills and interests

    📚 Explore suitable courses

    🏫 Find matching colleges

    ✨ LET AI HELP YOU EXPLORE YOUR FUTURE! ✨

    """
)


# 7. LAUNCH GRADIO INTERFACE
#Starts the Gradio application and opens it in the browser.

print("🚀 Starting Colourful Gradio Interface...")


interface.launch(

    server_name="127.0.0.1",

    server_port=None,

    inbrowser=True,

    show_error=True,

    # 💜 GRADIO 6.0 THEME
    #Customizes the interface with colors, backgrounds, buttons, borders, and other visual effects.

    theme=gr.themes.Soft(

        primary_hue="violet",
        secondary_hue="pink",
        neutral_hue="slate"

    ),

    # 🌈 CUSTOM CSS

    css="""

    .gradio-container {

        background: linear-gradient(
            135deg,
            #e0c3fc,
            #f9d5e5,
            #c2e9fb,
            #d4fc79
        ) !important;

    }

    h1 {

        color: #6d28d9 !important;

        font-size: 30px !important;

        font-weight: 900 !important;

        text-align: center !important;

        text-shadow: 2px 2px 5px #d8b4fe;

    }

    .description {

        color: #4338ca !important;

        font-size: 16px !important;

        text-align: center !important;

        font-weight: 600 !important;

    }

    input, textarea {

        border-radius: 12px !important;

        border: 2px solid #c4b5fd !important;

    }

    label {

        color: #6b21a8 !important;

        font-weight: 700 !important;

    }

    .block {

        border-radius: 16px !important;

        border: 1px solid #ddd6fe !important;

        box-shadow: 0 5px 15px
        rgba(109, 40, 217, 0.12) !important;

    }

    button.primary {

        background: linear-gradient(
            90deg,
            #7c3aed,
            #db2777,
            #2563eb
        ) !important;

        color: white !important;

        border: none !important;

        border-radius: 14px !important;

        font-size: 17px !important;

        font-weight: 800 !important;

        padding: 12px !important;

    }

    button.primary:hover {

        transform: scale(1.02);

        filter: brightness(1.1);

    }

    input[type="range"] {

        accent-color: #9333ea !important;

    }

    footer {

        display: none !important;

    }

    """

)


# In[ ]:


Good morning everyone.

Today, I am going to present my project.

My project title is **Smart Career, Course and College Recommendation System**.

This project is mainly designed for students who have completed their higher secondary education.

Many students are confused about choosing the right course and career after Plus Two.

So, I developed this system to help students find suitable career fields, courses and colleges based on their marks, skills, interests and budget.

My project uses Machine Learning, specifically the Random Forest algorithm.

