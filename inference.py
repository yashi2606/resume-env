import os
import json
from openai import OpenAI
from env import ResumeEnv   # make sure file name correct

# ---------------- CONFIG ----------------
API_BASE_URL = os.getenv("API_BASE_URL", "https://api-inference.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "HuggingFaceH4/zephyr-7b-beta")
HF_TOKEN = os.getenv("HF_TOKEN")

client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN
)

# ---------------- LLM FUNCTION ----------------
def get_action_from_llm(jd, resumes):
    prompt = f"""
You are a hiring assistant.

Job Description:
{jd}

Resumes:
{json.dumps(resumes)}

Return ONLY valid JSON like:
{{"shortlist": [0,1]}}
"""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        output = response.choices[0].message.content.strip()

        # 🔥 clean output (important)
        if "```" in output:
            output = output.split("```")[1]

        return json.loads(output)

    except Exception as e:
        return {
            "shortlist": [0],
            "reason": f"fallback due to API error: {str(e)}"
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
        action = get_action_from_llm(obs["job_description"], obs["resumes"])

        obs, reward, done, info = env.step(action)

        rewards.append(f"{reward:.2f}")
        step += 1

        print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error=null")

    score = sum([float(r) for r in rewards]) / len(rewards)
    success = score > 0.5

    print(f"[END] success={str(success).lower()} steps={step} score={score:.2f} rewards={','.join(rewards)}")

# ---------------- MAIN ----------------
if __name__ == "__main__":
    for task in ["easy", "medium", "hard"]:
        run_task(task)