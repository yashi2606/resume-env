import os
import json
import requests
from env.environment import ResumeEnv

MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")
HF_TOKEN = os.getenv("HF_TOKEN")

API_URL = f"https://api-inference.huggingface.co/models/{MODEL_NAME}"

headers = {
    "Authorization": f"Bearer {HF_TOKEN}"
}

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

Return ONLY JSON:
{{"shortlist": [1,2]}}
"""

    try:
        result = call_llm(prompt)

        # HF output handling
        if isinstance(result, list):
            text = result[0].get("generated_text", "")
        else:
            text = str(result)

        # extract JSON
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)

        if match:
            return json.loads(match.group())

        raise Exception("No JSON found")

    except Exception as e:
        shortlisted = []

        for r in resumes:
            if "Python" in r.get("skills", []):
                shortlisted.append(r["id"])

        return {
            "shortlist": shortlisted,
            "reason": str(e)
        }


def run_task(task):
    env = ResumeEnv(task)
    obs = env.reset()

    print(f"[START] task={task}")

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

    print(f"[END] score={sum(rewards)/len(rewards) if rewards else 0:.2f}")


if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)