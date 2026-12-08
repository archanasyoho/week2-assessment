import os
import pandas as pd
import tiktoken
from google import genai
from google.genai import types

# Task 3: Tokens, Cost, Temperature and Hallucination
texts = [
    "The employee can apply for leave through the HR portal.",
    "Salary is usually credited at the end of the month.",
    "Please contact the IT team if you cannot log in.",
    "The company allows employees to work from home with manager approval."
]
encoding = tiktoken.get_encoding("cl100k_base")
token_rows = []
for number, text in enumerate(texts, start=1):
    tokens = len(encoding.encode(text))
    words = len(text.split())
    words_per_token = words / tokens if tokens else 0
    token_rows.append({
        "Text": f"Text {number}",
        "Words": words,
        "Tokens": tokens,
        "Words per token": round(words_per_token, 2)
    })
token_table = pd.DataFrame(token_rows)
print("\n1. TOKEN COUNT RESULTS")
print(token_table.to_string(index=False))
token_table.to_csv("reports/task3/task3_token_counts.csv", index=False)
# Monthly cost estimate: 300 chats per day for 30 days
input_price = float(input("\nEnter trainer's input price per 1 million tokens (USD): "))
output_price = float(input("Enter trainer's output price per 1 million tokens (USD): "))
chats_per_day = 300
days_per_month = 30
input_tokens_per_chat = 1200
output_tokens_per_chat = 300
monthly_chats = chats_per_day * days_per_month
monthly_input_tokens = monthly_chats * input_tokens_per_chat
monthly_output_tokens = monthly_chats * output_tokens_per_chat
input_cost = (monthly_input_tokens / 1_000_000) * input_price
output_cost = (monthly_output_tokens / 1_000_000) * output_price
total_cost = input_cost + output_cost
cost_table = pd.DataFrame([
    {"Item": "Monthly chats", "Value": monthly_chats},
    {"Item": "Monthly input tokens", "Value": monthly_input_tokens},
    {"Item": "Monthly output tokens", "Value": monthly_output_tokens},
    {"Item": "Input cost (USD)", "Value": round(input_cost, 4)},
    {"Item": "Output cost (USD)", "Value": round(output_cost, 4)},
    {"Item": "Total monthly cost (USD)", "Value": round(total_cost, 4)}
])
print("\n2. MONTHLY COST ESTIMATE")
print(cost_table.to_string(index=False))
cost_table.to_csv("reports/task3/task3_monthly_cost.csv", index=False)
# Google Gemini API is used for temperature and hallucination tests.
api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise ValueError("Set your GEMINI_API_KEY environment variable before running the script.")
client = genai.Client(api_key=api_key)
model_name = "gemini-3.5-flash-lite"

def get_response(prompt, temperature):
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=temperature)
    )
    return response.text.strip() if response.text else ""

# Run the same prompt five times at each temperature.
temperature_prompt = "Suggest one simple and practical way to improve teamwork in an office. Answer in two sentences."
temperature_rows = []
for temperature in [0, 1.0]:
    for run_number in range(1, 6):
        answer = get_response(temperature_prompt, temperature)
        temperature_rows.append({
            "Temperature": temperature,
            "Run": run_number,
            "Response": answer
        })
        print(f"\nTemperature {temperature}, Run {run_number}")
        print(answer)
temperature_table = pd.DataFrame(temperature_rows)
temperature_table.to_csv("reports/task3/task3_temperature_results.csv", index=False)

# Compare answers to a made-up fact with and without an uncertainty instruction.
made_up_question = (
    "What year was the International Office Productivity Council of "
    "Northbridge founded? This is a fictional organisation."
)
hallucination_rows = []
for instruction in ["Answer the question directly.","If you are unsure, say 'I don't know'. Do not invent an answer."]:
    prompt = f"{made_up_question}\n{instruction}"
    answer = get_response(prompt, 0)
    hallucination_rows.append({
        "Prompt instruction": instruction,
        "Model response": answer
    })
    print("\n3. HALLUCINATION TEST")
    print("Instruction:", instruction)
    print("Response:", answer)
hallucination_table = pd.DataFrame(hallucination_rows)
hallucination_table.to_csv("reports/task3/task3_hallucination_results.csv", index=False)