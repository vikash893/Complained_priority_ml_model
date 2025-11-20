import joblib

pipe = joblib.load("priority_model.pkl")

while True:
    complaint = input("Enter complaint: ")
    pred = pipe.predict([complaint])[0]
    print("Priority:", pred)
