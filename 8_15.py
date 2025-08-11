import time
import requests
import pandas as pd

# ===== CONFIG =====
CSV_PATH = "oldtweet50_human.csv"   # updates this file in place
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:7b"
TEMPERATURE = 0
MAX_TOKENS = 64
SLEEP_BETWEEN_CALLS = 0.2

def build_user_prompt(tweet: str) -> str:
    return (
        "You are a psychologist analyzing the affect of tweets written in Mandarin Chinese.\n\n"
        "Please rate the sentiment of the following tweet using two separate and independent dimensions:\n"
        "- Positivity: rate from 1 (not at all positive) to 5 (extremely positive)\n"
        "- Negativity: rate from 1 (not at all negative) to 5 (extremely negative)\n\n"
        "Respond with two numbers only, separated by a comma. No additional text or explanation necessary.\n\n"
        f"Tweet: {tweet}"
    )

def call_ollama(prompt: str) -> str | None:
    payload = {
        "model": MODEL,
        "stream": False,
        "options": {"temperature": TEMPERATURE, "num_predict": MAX_TOKENS},
        "messages": [
            {"role": "system", "content": "Respond exactly as instructed by the user."},
            {"role": "user", "content": prompt}
        ]
    }
    r = requests.post(OLLAMA_URL, json=payload, timeout=120)
    r.raise_for_status()
    data = r.json()
    return data.get("message", {}).get("content", "").strip()

def main():
    df = pd.read_csv(CSV_PATH)
    tweet_col = df.columns[0]

    positivity_scores, negativity_scores = [], []

    for i, row in df.iterrows():
        tweet = str(row.get(tweet_col, "")).strip()
        output = call_ollama(build_user_prompt(tweet))
        pos_str, neg_str = output.split(",")
        pos = pos_str.strip()
        neg = neg_str.strip()

        positivity_scores.append(pos)
        negativity_scores.append(neg)
        time.sleep(SLEEP_BETWEEN_CALLS)

    df["Positivity"] = positivity_scores
    df["Negativity"] = negativity_scores
    df.to_csv(CSV_PATH, index=False)
    print(f"Updated {CSV_PATH} with Positivity/Negativity using {MODEL}.")

if __name__ == "__main__":
    main()
