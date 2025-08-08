"""import pandas as pd
from pymongo import MongoClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
client = MongoClient("mongodb://localhost:27017")
db = client["ml_app"]
collection = db["food_dataset"]

data = list(collection.find({}, {"_id": 0}))  
df = pd.DataFrame(data)



label_encoders = {}
encode_columns = ["mood", "time_of_day", "diet", "food_prediction"]

for col in encode_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

X = df.drop(columns=["food_prediction"])
y = df["food_prediction"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

joblib.dump(model, "food_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

#accuracy = model.score(X_test, y_test)
#print(f"✅ Model trained successfully! Accuracy: {accuracy:.2f}")"""

import pandas as pd
from pymongo import MongoClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# ✅ Connect to correct MongoDB
client = MongoClient("mongodb://localhost:27017")
db = client["Food_prediction"]                 # ← correct DB name
collection = db["dataset"]             # ← correct collection name

# ✅ Load data from MongoDB
data = list(collection.find({}, {"_id": 0}))
df = pd.DataFrame(data)

# ✅ Debug: Show column names
print("📄 Available columns in DataFrame:", df.columns.tolist())


# ✅ Label encode categorical columns
label_encoders = {}
for col in ["mood", "time_of_day", "diet", "food_prediction"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# ✅ Define features and target
X = df.drop(columns=["food_prediction"])
y = df["food_prediction"]

# ✅ Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ✅ Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# ✅ Save model and encoders
joblib.dump(model, "food_model.pkl")
joblib.dump(label_encoders, "label_encoders.pkl")

# ✅ Show accuracy
accuracy = model.score(X_test, y_test)
print(f"✅ Model trained successfully! Accuracy: {accuracy:.2f}")