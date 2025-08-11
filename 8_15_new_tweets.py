import re
import time
import requests
import pandas as pd

OLD_CSV = "oldtweet50_human.csv"   # first col = tweet, columns 'Pos' and 'Neg' exist
NEW_CSV = "newtweet50.csv"         # will be UPDATED in place

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "qwen2.5:7b"
TEMPERATURE = 0
MAX_TOKENS = 64
SLEEP = 0.2

def main():
    df_old = pd.read_csv(OLD_CSV, engine="python")
    df_old = df_old.loc[:, ~df_old.columns.astype(str).str.match(r"^Unnamed")]
    text_old = df_old.columns[0]
    pos_col, neg_col = "Pos", "Neg"

    lines = []
    for _, r in df_old.iterrows():
        t = str(r[text_old])
        p = int(r["Pos"])
        n = int(r["Neg"])
        lines.append(f"{t} -> {p},{n}")
    examples_block = "\n".join(lines)

    df_new = pd.read_csv(NEW_CSV, engine="python")
    df_new = df_new.loc[:, ~df_new.columns.astype(str).str.match(r"^Unnamed")]

    df_new = df_new.drop(columns=["Pos", "Neg"], errors="ignore")
    text_new = df_new.columns[0]

    pos_out, neg_out = [], []

    for i, row in df_new.iterrows():
        tweet = re.sub(r"\s+", " ", str(row[text_new]).strip())
        if not tweet:
            pos_out.append(None); neg_out.append(None); continue

        prompt = (
            "You are a psychologist analyzing the sentiment affect of tweets written in Mandarin Chinese.\n"
            "Rate TWO independent dimensions, each an integer 1–5:\n"
            "- Positivity: 1 (not at all positive) … 5 (extremely positive)\n"
            "- Negativity: 1 (not at all negative) … 5 (extremely negative)\n"
            "They are NOT inverses; both can be high (mixed feelings) or both low (neutral/flat).\n\n"
            "Rubric examples (FORMAT: tweet -> x,y):\n"
            f"{examples_block}\n\n"
            "Respond with TWO NUMBERS ONLY, separated by a comma. No extra text.\n\n"
            f"Tweet: {tweet}"
        )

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
        out = r.json().get("message", {}).get("content", "").strip()

        x, y = out.split(",")
        pos_out.append(x.strip())
        neg_out.append(y.strip())
        time.sleep(SLEEP)

    df_new["Pos"] = pos_out
    df_new["Neg"] = neg_out
    df_new.to_csv(NEW_CSV, index=False)
    print(f"Updated {NEW_CSV} with Pos/Neg using {MODEL} and full rubric from {OLD_CSV}")

if __name__ == "__main__":
    main()
