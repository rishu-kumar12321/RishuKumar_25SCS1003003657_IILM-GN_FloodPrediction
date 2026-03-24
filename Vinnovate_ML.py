# flood_gui_with_search.py
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import numpy as np
import math
import os
from sklearn.linear_model import LogisticRegression
from sklearn import model_selection

# -------------------------- CONFIG / PATHS --------------------------
RAIN_DATA_PATH = r"/Users/rishukumar/Desktop/AI ML PROJECT/RainData.xlsx"
FLOOD_DATES_PATH = r"/Users/rishukumar/Desktop/AI ML PROJECT/FloodDates.xlsx"
# optional city list file (one city per line) - put india_cities.txt or india_cities.csv in same folder to enable
CITY_LIST_TXT = "india_cities.txt"
CITY_LIST_CSV = "india_cities.csv"

# -------------------------- LOAD & PREPARE ML MODEL --------------------------
def load_ml_model():
    # Loads the data, builds logistic regression model (same pipeline as your script)
    try:
        df = pd.read_excel(RAIN_DATA_PATH)
        df1 = pd.read_excel(FLOOD_DATES_PATH)
    except Exception as e:
        messagebox.showerror("File Error", f"Could not load Excel files:\n{e}")
        raise

    # data preparation (kept similar to your script)
    if "Total" in df.columns:
        df.drop(["Total"], axis=1, inplace=True)
    if "Year" in df.columns:
        df.set_index("Year", inplace=True)

    month_year = []
    rainfall = []
    for year in df.index:
        rainfall.append(list(df.loc[year]))
        for month in df.loc[df.index == year]:
            month_year.append(month + f"{year}")

    rainfall = np.array(rainfall).flatten()
    month_year = np.array(month_year)
    data = pd.DataFrame({"MonthYear": month_year, "Rainfall": rainfall})

    df1.sort_values(by="Year", inplace=True)
    flooddata = [df1["Month"].iloc[i] + f"{df1['Year'].iloc[i]}" for i in range(len(df1))]

    data["output"] = np.nan
    c = 0
    for i in range(len(data["MonthYear"])):
        if c < len(flooddata):
            if data.at[i, "MonthYear"] == flooddata[c]:
                data.at[i, "output"] = 1
                c += 1
            else:
                data.at[i, "output"] = 0
        else:
            data = data.fillna(0)
            break

    X = np.array(data.drop(["output", "MonthYear"], axis=1))
    y = np.array(data["output"])

    X_train, X_test, y_train, y_test = model_selection.train_test_split(X, y, test_size=0.2, random_state=42)

    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train, y_train)

    coeff = clf.coef_
    inter = clf.intercept_

    # shifted sigmoid function (keeps your custom bias)
    def sigmoid(val):
        # val expected a numeric scalar
        try:
            # coeff and inter are numpy arrays; do scalar math and return scalar float
            linear = float(coeff * val + inter / 4)
            return 1.0 / (1.0 + math.exp(-linear))
        except Exception:
            # fallback if shapes mismatch
            linear = float(np.sum(coeff) * val + np.sum(inter) / 4.0)
            return 1.0 / (1.0 + math.exp(-linear))

    return clf, sigmoid

# Build model and sigmoid on startup (will raise if files missing)
try:
    clf_model, model_sigmoid = load_ml_model()
except Exception:
    # If loading fails, stop startup (user will see the error from messagebox)
    raise SystemExit("ML data loading failed - fix file paths and retry.")

# -------------------------- LOAD CITY LIST (optional) --------------------------
def load_city_list():
    cities = {}
    # small default map for a few sample cities (used if user types one of these)
    default_map = {
        "mumbai": 45, "delhi": 20, "chennai": 35, "kolkata": 40,
        "bangalore": 30, "hyderabad": 28, "jaipur": 15, "lucknow": 18
    }
    # attempt to load a user-provided city list (txt or csv) in the same folder
    if os.path.exists(CITY_LIST_TXT):
        try:
            with open(CITY_LIST_TXT, "r", encoding="utf-8") as f:
                for line in f:
                    name = line.strip()
                    if name:
                        # default adjustment unknown; keep as 0 unless present in default_map
                        cities[name.lower()] = default_map.get(name.lower(), 0)
        except Exception:
            pass
    elif os.path.exists(CITY_LIST_CSV):
        try:
            df_cities = pd.read_csv(CITY_LIST_CSV)
            # expect at least a column with city names or first column as names
            col = df_cities.columns[0]
            for name in df_cities[col].astype(str).tolist():
                if name:
                    cities[name.strip().lower()] = default_map.get(name.strip().lower(), 0)
        except Exception:
            pass

    # If no external list found, return default_map (lowercased keys)
    if not cities:
        return {k.lower(): v for k, v in default_map.items()}
    else:
        # merge defaults into loaded list (so known cities get a sensible factor)
        merged = {**{k.lower(): v for k, v in default_map.items()}, **cities}
        return merged

location_rainfall_map = load_city_list()

# -------------------------- GUI --------------------------
# NEW COLOR PALETTE
BG = "#EAF0FF"
CARD_BG = "#FFFFFF"
TITLE_COLOR = "#1A3C8C"
LABEL_COLOR = "#2C3E50"
BTN_BG = "#3F51B5"
BTN_HOVER = "#5C6BC0"
RESULT_BG = "#F7F9FF"

root = tk.Tk()
root.title("Flood Prediction (City + Rainfall)")
root.geometry("560x420")
root.resizable(False, False)
root.configure(bg=BG)

# --------------------- TITLE --------------------- #
title = tk.Label(
    root,
    text="🌧️ Flood Prediction — Enter City & Rainfall",
    font=("Helvetica Neue", 18, "bold"),
    fg=TITLE_COLOR,
    bg=BG
)
title.pack(pady=(20, 10))


# --------------------- INPUT CARD --------------------- #
input_card = tk.Frame(root, bg=CARD_BG, bd=0, relief="flat")
input_card.pack(pady=10, padx=20, fill="x")

# Function to create beautiful Entry box
def create_entry(parent, width):
    entry = tk.Entry(
        parent,
        font=("Helvetica", 13),
        width=width,
        bg="white",                # fixes black background issue
        fg="black",                # text visible
        insertbackground="black",  # cursor visible
        relief="solid",
        bd=1,
        highlightthickness=1,
        highlightbackground="#B0BEC5",
        highlightcolor="#3F51B5"
    )
    return entry


# CITY FIELD
tk.Label(input_card, text="City Name:", font=("Helvetica", 13, "bold"),
         bg=CARD_BG, fg=LABEL_COLOR).grid(row=0, column=0, pady=12, padx=12, sticky="w")

city_entry = create_entry(input_card, width=28)
city_entry.grid(row=0, column=1, padx=12, pady=12)


# RAINFALL FIELD
tk.Label(input_card, text="Rainfall (mm):", font=("Helvetica", 13, "bold"),
         bg=CARD_BG, fg=LABEL_COLOR).grid(row=1, column=0, pady=12, padx=12, sticky="w")

rain_entry = create_entry(input_card, width=12)
rain_entry.grid(row=1, column=1, padx=12, pady=12, sticky="w")


# --------------------- RESULT CARD --------------------- #
result_card = tk.Frame(root, bg=RESULT_BG, bd=1, relief="solid")
result_card.pack(pady=20, padx=20, fill="x")

result_title = tk.Label(result_card, text="Prediction Result",
                        font=("Helvetica", 14, "bold"),
                        bg=RESULT_BG, fg=TITLE_COLOR)
result_title.pack(pady=(10, 0))

result_text = tk.Label(result_card, text="Enter details and press Predict",
                       font=("Helvetica", 12),
                       bg=RESULT_BG, fg=LABEL_COLOR)
result_text.pack(pady=10)

# Buttons
def predict_action():
    city_in = city_entry.get().strip()
    rain_in = rain_entry.get().strip()
    if rain_in == "":
        messagebox.showerror("Input Error", "Please enter today's rainfall in mm.")
        return
    try:
        rain_val = float(rain_in)
    except ValueError:
        messagebox.showerror("Input Error", "Rainfall must be a number (mm).")
        return

    # Option A: free-text city. Use city map only if key exists (case-insensitive).
    city_key = city_in.lower()
    location_adj = 0
    if city_key in location_rainfall_map:
        location_adj = location_rainfall_map[city_key]
        source = " (adjustment found)"
    else:
        source = " (no location adjustment - free-text mode)"

    adjusted_rain = rain_val + location_adj

    # get prediction and confidence using model_sigmoid
    try:
        pred_prob = model_sigmoid(adjusted_rain)  # scalar between 0 and 1
    except Exception:
        # fallback: try numeric conversion if needed
        pred_prob = float(model_sigmoid(float(adjusted_rain)))

    decision = 1 if pred_prob >= 0.5 else 0
    conf_pct = pred_prob * 100

    # display nicely
    if decision == 1:
        header = f"⚠️ High Flood Risk{source}"
        color = "red"
    else:
        header = f"✔️ Low Flood Risk{source}"
        color = "green"

    result_text.config(text=f"{header}\nAdjusted Rainfall: {adjusted_rain:.2f} mm\nConfidence: {conf_pct:.2f}%",
                       fg=color)

predict_btn = tk.Button(root, text="Predict", font=("Arial", 12, "bold"), bg="#357ae8", fg="white", command=predict_action)
predict_btn.pack(pady=(6,10))

# Helper: clear placeholders on focus (light placeholder behaviour)
def on_city_focus_in(event):
    if city_entry.get() == "":
        city_entry.config(fg="black")

def on_rain_focus_in(event):
    if rain_entry.get() == "":
        rain_entry.config(fg="black")

city_entry.bind("<FocusIn>", on_city_focus_in)
rain_entry.bind("<FocusIn>", on_rain_focus_in)

# Start GUI loop
root.mainloop()
  