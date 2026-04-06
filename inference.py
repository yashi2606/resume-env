from env.environment import ResumeEnv

env = ResumeEnv("easy")

obs = env.reset()

print(f"[START] task=easy env=resume_env model=dummy-model")

rewards = []
done = False

for step in range(1, 6):

    # dummy agent (baseline)
    action = {
        "shortlist": [1],
        "reason": "Python matches job description"
    }

    obs, reward, done, _ = env.step(action)
    rewards.append(f"{reward:.2f}")

    print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error=null")

    if done:
        break

print(f"[END] success={str(done).lower()} steps={step} score={reward:.2f} rewards={','.join(rewards)}")