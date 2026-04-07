import os
import json
import requests
import re
from env.environment import ResumeEnv

# ---------------- CONFIG ----------------
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")
HF_TOKEN = os.getenv("HF_TOKEN")

API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"

headers = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

# ---------------- LLM FUNCTION ----------------
def call_llm(prompt):
    response = requests.post(
        API_URL,
        headers=headers,
        json={
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": 256,
                "temperature": 0
            }
        }
    )

    return response.json()


def get_action_from_llm(jd, resumes):
    prompt = f"""
You are a hiring assistant.

Job Description:
{jd}

Resumes:
{json.dumps(resumes)}

Return ONLY valid JSON:
{{"shortlist": [1,2]}}
"""

    try:
        result = call_llm(prompt)

        # ---------------- SAFE OUTPUT EXTRACTION ----------------
        if isinstance(result, list):
            text = result[0].get("generated_text", "")
        elif isinstance(result, dict):
            text = result.get("generated_text", str(result))
        else:
            text = str(result)

        # ---------------- JSON EXTRACTION ----------------
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())

        raise ValueError("No valid JSON found")

    except Exception as e:
        # ---------------- FALLBACK ----------------
        shortlisted = []

        for i, r in enumerate(resumes):
            skills = " ".join(r.get("skills", []))

            if "Python" in skills:
                shortlisted.append(r.get("id", i))

        return {
            "shortlist": shortlisted,
            "reason": f"fallback: {str(e)}"
        }

# ---------------- RUN TASK ----------------
def run_task(task):
    env = ResumeEnv(task)
    obs = env.reset()

    print(f"[START] task={task} env=resume_env model={MODEL_NAME}")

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

        print(f"[STEP] step={step} action={action} reward={reward:.2f} done={done} error=null")

    score = sum(rewards) / len(rewards) if rewards else 0
    success = score > 0.5

    print(f"[END] success={success} steps={step} score={score:.2f} rewards={rewards}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)