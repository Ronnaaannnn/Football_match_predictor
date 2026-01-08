import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import tkinter as tk
from tkinter import ttk, messagebox
import threading

# =========================
# 1. Load & Train Model
# =========================
def train_model():
    df = pd.read_csv("football_matches.csv")
    
    def match_result(row):
        if row["Home_Team_Score"] > row["Away_Team_Score"]:
            return "Team_A Win"
        elif row["Home_Team_Score"] < row["Away_Team_Score"]:
            return "Team_B Win"
        else:
            return "Draw"
    
    df["Result"] = df.apply(match_result, axis=1)
    df["Team_A"] = df["Home_Team"]
    df["Team_B"] = df["Away_Team"]
    
    X = df[["Team_A", "Team_B"]]
    y = df["Result"]
    
    preprocessor = ColumnTransformer(
        transformers=[
            ("teams", OneHotEncoder(handle_unknown="ignore"), ["Team_A", "Team_B"])
        ]
    )
    
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(
                solver="lbfgs",
                max_iter=1000
            ))
        ]
    )
    
    model.fit(X, y)
    return model

# =========================
# 2. Football Predictor UI
# =========================
class FootballPredictorUI:
    def __init__(self, root):
        self.root = root
        self.root.title("⚽ Football Match Predictor")
        self.root.geometry("900x750")
        self.root.configure(bg="#0a1128")
        self.model = None
        
        # Load model in background
        self.status_label = tk.Label(
            root, 
            text="🔄 Loading model...", 
            font=("Arial", 12),
            bg="#0a1128",
            fg="#ffffff"
        )
        self.status_label.pack(pady=20)
        
        threading.Thread(target=self.load_model, daemon=True).start()
    
    def load_model(self):
        try:
            self.model = train_model()
            self.root.after(0, self.create_ui)
        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Error", f"Failed to load model: {str(e)}"))
    
    def create_ui(self):
        self.status_label.destroy()
        
        # Header
        header_frame = tk.Frame(self.root, bg="#1a237e", height=100)
        header_frame.pack(fill="x", pady=(0, 20))
        header_frame.pack_propagate(False)
        
        title = tk.Label(
            header_frame,
            text="⚽ FOOTBALL MATCH PREDICTOR",
            font=("Arial Black", 28, "bold"),
            bg="#1a237e",
            fg="#ffffff"
        )
        title.pack(pady=25)
        
        # Main Container
        main_frame = tk.Frame(self.root, bg="#0a1128")
        main_frame.pack(expand=True, fill="both", padx=30)
        
        # Teams Input Section
        teams_card = tk.Frame(main_frame, bg="#1e3a5f", bd=0, relief="flat")
        teams_card.pack(pady=20, padx=20, fill="x")
        
        # Card Title
        card_title = tk.Label(
            teams_card,
            text="⚽ SELECT TEAMS",
            font=("Arial", 16, "bold"),
            bg="#1e3a5f",
            fg="#4fc3f7"
        )
        card_title.pack(pady=(20, 10))
        
        # Team 1 Section
        team1_frame = tk.Frame(teams_card, bg="#1e3a5f")
        team1_frame.pack(pady=10, padx=30, fill="x")
        
        team1_label = tk.Label(
            team1_frame,
            text="🏠 Team 1 (Home):",
            font=("Arial", 14, "bold"),
            bg="#1e3a5f",
            fg="#ffffff",
            anchor="w"
        )
        team1_label.pack(anchor="w", pady=(0, 5))
        
        self.team1_entry = tk.Entry(
            team1_frame,
            font=("Arial", 14),
            bg="#ffffff",
            fg="#1a237e",
            insertbackground="#1a237e",
            relief="flat",
            bd=0
        )
        self.team1_entry.pack(fill="x", ipady=10, pady=(0, 5))
        self.team1_entry.insert(0, "Real Madrid")
        
        team1_border = tk.Frame(team1_frame, bg="#4fc3f7", height=2)
        team1_border.pack(fill="x")
        
        # VS Label
        vs_label = tk.Label(
            teams_card,
            text="VS",
            font=("Arial Black", 20, "bold"),
            bg="#1e3a5f",
            fg="#ff6b6b"
        )
        vs_label.pack(pady=15)
        
        # Team 2 Section
        team2_frame = tk.Frame(teams_card, bg="#1e3a5f")
        team2_frame.pack(pady=10, padx=30, fill="x")
        
        team2_label = tk.Label(
            team2_frame,
            text="✈️ Team 2 (Away):",
            font=("Arial", 14, "bold"),
            bg="#1e3a5f",
            fg="#ffffff",
            anchor="w"
        )
        team2_label.pack(anchor="w", pady=(0, 5))
        
        self.team2_entry = tk.Entry(
            team2_frame,
            font=("Arial", 14),
            bg="#ffffff",
            fg="#1a237e",
            insertbackground="#1a237e",
            relief="flat",
            bd=0
        )
        self.team2_entry.pack(fill="x", ipady=10, pady=(0, 5))
        self.team2_entry.insert(0, "Atletico Madrid")
        
        team2_border = tk.Frame(team2_frame, bg="#4fc3f7", height=2)
        team2_border.pack(fill="x")
        
        # Predict Button
        predict_btn = tk.Button(
            teams_card,
            text="⚡ PREDICT MATCH RESULT",
            font=("Arial", 14, "bold"),
            bg="#4caf50",
            fg="#000000",
            activebackground="#45a049",
            activeforeground="#000000",
            relief="flat",
            bd=0,
            cursor="hand2",
            command=self.predict_match
        )
        predict_btn.pack(pady=20, ipady=12, ipadx=40)
        
        # Results Section
        self.results_frame = tk.Frame(main_frame, bg="#1e3a5f", bd=0, relief="flat")
        self.results_frame.pack(pady=20, padx=20, fill="both", expand=True)
        
        results_title = tk.Label(
            self.results_frame,
            text="📊 MATCH PREDICTION",
            font=("Arial", 16, "bold"),
            bg="#1e3a5f",
            fg="#4fc3f7"
        )
        results_title.pack(pady=(20, 10))
        
        self.prediction_label = tk.Label(
            self.results_frame,
            text="Enter teams and click predict",
            font=("Arial", 13),
            bg="#1e3a5f",
            fg="#b0bec5",
            justify="center"
        )
        self.prediction_label.pack(pady=10)
        
        self.probabilities_frame = tk.Frame(self.results_frame, bg="#1e3a5f")
        self.probabilities_frame.pack(pady=10, padx=30, fill="both", expand=True)
    
    def predict_match(self):
        team1 = self.team1_entry.get().strip()
        team2 = self.team2_entry.get().strip()
        
        if not team1 or not team2:
            messagebox.showwarning("Input Required", "Please enter both team names!")
            return
        
        if team1.lower() == team2.lower():
            messagebox.showwarning("Invalid Input", "Teams must be different!")
            return
        
        try:
            match = pd.DataFrame({
                "Team_A": [team1],
                "Team_B": [team2]
            })
            
            prediction = self.model.predict(match)[0]
            probabilities = self.model.predict_proba(match)[0]
            classes = self.model.classes_
            
            # Update prediction label
            result_text = prediction
            if prediction == "Team_A Win":
                result_text = f"{team1} Wins"
            elif prediction == "Team_B Win":
                result_text = f"{team2} Wins"
            else:
                result_text = "Draw"
            
            result_emoji = "🏆" if "Win" in prediction else "🤝"
            
            # Get the probability for the predicted outcome
            pred_prob = probabilities[list(classes).index(prediction)]
            
            self.prediction_label.config(
                text=f"{result_emoji} Predicted Result: {result_text} ({pred_prob*100:.1f}%)",
                font=("Arial Black", 16, "bold"),
                fg="#4caf50"
            )
            
            # Clear previous probabilities
            for widget in self.probabilities_frame.winfo_children():
                widget.destroy()
            
            # Display probabilities with bars
            colors = {
                "Team_A Win": "#4caf50",
                "Team_B Win": "#f44336",
                "Draw": "#ff9800"
            }
            
            for cls, prob in zip(classes, probabilities):
                prob_container = tk.Frame(self.probabilities_frame, bg="#1e3a5f")
                prob_container.pack(pady=8, fill="x")
                
                label_text = cls
                if cls == "Team_A Win":
                    label_text = f"🏆 {team1} Win"
                elif cls == "Team_B Win":
                    label_text = f"🏆 {team2} Win"
                else:
                    label_text = "🤝 Draw"
                
                label_frame = tk.Frame(prob_container, bg="#1e3a5f")
                label_frame.pack(fill="x")
                
                prob_label = tk.Label(
                    label_frame,
                    text=label_text,
                    font=("Arial", 12, "bold"),
                    bg="#1e3a5f",
                    fg="#ffffff",
                    anchor="w"
                )
                prob_label.pack(side="left", padx=(0, 10))
                
                prob_percent = tk.Label(
                    label_frame,
                    text=f"{prob*100:.1f}%",
                    font=("Arial", 12, "bold"),
                    bg="#1e3a5f",
                    fg=colors.get(cls, "#ffffff")
                )
                prob_percent.pack(side="right")
                
                # Progress bar
                bar_bg = tk.Frame(prob_container, bg="#0a1128", height=25)
                bar_bg.pack(fill="x", pady=(5, 0))
                
                bar_fill = tk.Frame(
                    bar_bg, 
                    bg=colors.get(cls, "#ffffff"),
                    height=25
                )
                bar_fill.place(x=0, y=0, relwidth=prob, relheight=1)
                
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error: {str(e)}")

# =========================
# 3. Run Application
# =========================
if __name__ == "__main__":
    root = tk.Tk()
    app = FootballPredictorUI(root)
    root.mainloop()