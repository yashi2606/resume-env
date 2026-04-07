import os
import json
import re
import requests
from env.environment import ResumeEnv

# ---------------- CONFIG ----------------
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")
HF_TOKEN = os.getenv("HF_TOKEN")

API_URL = "https://router.huggingface.co/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

# ---------------- CALL MODEL ----------------
def call_llm(prompt):
    response = requests.post(
        API_URL,
        headers={
            "Authorization": f"Bearer {HF_TOKEN}",
            "Content-Type": "application/json"
        },
        json={
            "model": MODEL_NAME,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "temperature": 0,
            "max_tokens": 200
        }
    )

    return response.json()

# ---------------- GET ACTION ----------------
def get_action_from_llm(jd, resumes):

    prompt = f"""
You are a strict JSON generator.

Job Description:
{jd}

Resumes:
{json.dumps(resumes)}

RULES:
- Output ONLY valid JSON
- NO explanation
- NO Python dict format
- MUST use DOUBLE QUOTES

Example:
{{"shortlist": [1, 2]}}
"""

    try:
        result = call_llm(prompt)

        # HF response handling
        if isinstance(result, list) and "generated_text" in result[0]:
            text = result["choices"][0]["message"]["content"]
        else:
            text = str(result)

        # 🔥 FIX: single quote → double quote
        text = text.replace("'", '"')

        # extract JSON safely
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())

        raise Exception("No valid JSON found")

    except Exception as e:
        shortlisted = []

        for r in resumes:
            if "Python" in r.get("skills", []):
                shortlisted.append(r["id"])

        return {
            "shortlist": shortlisted,
            "reason": str(e)
        }

# ---------------- RUN ENV ----------------
def run_task(task):

    env = ResumeEnv(task)
    obs = env.reset()

    print(f"\n[START] task={task}")

    rewards = []
    step = 0
    done = False

    while not done and step < 5:

        jd = obs.jd
        resumes = obs.resumes

        action = get_action_from_llm(jd, resumes)

        obs, reward, done, info = env.step(action)

        rewards.append(reward)
        step += 1

        print(f"[STEP] {step} reward={reward:.2f} action={action}")

    score = sum(rewards) / len(rewards) if rewards else 0

    print(f"[END] task={task} score={score:.2f}")


# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)