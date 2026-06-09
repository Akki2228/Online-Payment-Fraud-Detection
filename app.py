import gradio as gr
import pickle
import pandas as pd

# Load model
with open("DecisionTreeClassifier.pkl", "rb") as f:
    model = pickle.load(f)

# 🔥 GET FEATURES FROM MODEL
try:
    columns = model.feature_names_in_
except:
    columns = None


def predict_fraud(step, amount, oldbalanceOrg, newbalanceOrg,
                  oldbalanceDest, newbalanceDest, isFlaggedFraud,
                  transaction_type):

    if columns is None:
        return "❌ Model missing feature names. Retrain using pandas DataFrame."

    try:
        # Base input
        input_dict = {
            'step': step,
            'amount': amount,
            'oldbalanceOrg': oldbalanceOrg,
            'newbalanceOrg': newbalanceOrg,
            'oldbalanceDest': oldbalanceDest,
            'newbalanceDest': newbalanceDest,
            'isFlaggedFraud': isFlaggedFraud
        }

        # Initialize all features = 0
        for col in columns:
            if col not in input_dict:
                input_dict[col] = 0

        # Activate selected transaction type
        type_col = f"type_{transaction_type}"
        if type_col in input_dict:
            input_dict[type_col] = 1

        # Create dataframe in exact order
        input_df = pd.DataFrame([[input_dict[col] for col in columns]], columns=columns)

        # Predict
        prob = model.predict_proba(input_df)[0][1]

        # 🔥 Lower threshold (important)
        threshold = 0.3

        if prob >= threshold:
            return f"🚨 Fraud Detected\nConfidence: {prob:.2f}"
        else:
            return f"✅ Genuine\nConfidence: {1 - prob:.2f}"

    except Exception as e:
        return f"Error: {str(e)}"


# UI
with gr.Blocks() as demo:
    gr.Markdown("# 💳 Fraud Detection System")

    step = gr.Number(label="Step")
    amount = gr.Number(label="Amount")
    oldbalanceOrg = gr.Number(label="Old Balance (Sender)")
    newbalanceOrg = gr.Number(label="New Balance (Sender)")
    oldbalanceDest = gr.Number(label="Old Balance (Receiver)")
    newbalanceDest = gr.Number(label="New Balance (Receiver)")
    isFlaggedFraud = gr.Radio([0,1], label="Flagged Fraud")

    transaction_type = gr.Dropdown(
        ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"],
        label="Transaction Type"
    )

    output = gr.Textbox(label="Result")

    gr.Button("Analyze").click(
        predict_fraud,
        inputs=[
            step, amount, oldbalanceOrg, newbalanceOrg,
            oldbalanceDest, newbalanceDest, isFlaggedFraud,
            transaction_type
        ],
        outputs=output
    )

demo.launch()