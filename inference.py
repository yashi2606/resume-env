from env.environment import ResumeEnv

tasks = ["easy", "medium", "hard"]

for task_name in tasks:

    env = ResumeEnv(task_name)
    obs = env.reset()

    print(f"[START] task={task_name} env=resume_env model=dummy-model")

    rewards = []
    done = False

    for step in range(1, 6):

        # simple baseline agent
        action = {
            "shortlist": [1],
            "reason": "Matching skills"
        }

        obs, reward, done, _ = env.step(action)
        rewards.append(f"{reward:.2f}")

        print(f"[STEP] step={step} action={action} reward={reward:.2f} done={str(done).lower()} error=null")

        if done:
            break

    print(f"[END] success={str(done).lower()} steps={step} score={reward:.2f} rewards={','.join(rewards)}")