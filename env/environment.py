class ResumeEnv:
    def __init__(self, task="easy"):
        self.task_name = task

        self.tasks = {
            "easy": {
                "jd": "Python developer",
                "resumes": [
                    {"id": 1, "skills": ["Python"]},
                    {"id": 2, "skills": ["Java"]}
                ],
                "correct": [1]
            },
            "medium": {
                "jd": "Backend developer (Python + SQL)",
                "resumes": [
                    {"id": 1, "skills": ["Python"]},
                    {"id": 2, "skills": ["Python", "SQL"]},
                    {"id": 3, "skills": ["Java", "SQL"]}
                ],
                "correct": [2]
            },
            "hard": {
                "jd": "Fullstack developer (Python, React, SQL)",
                "resumes": [
                    {"id": 1, "skills": ["Python", "React"]},
                    {"id": 2, "skills": ["Python", "React", "SQL"]},
                    {"id": 3, "skills": ["React", "SQL"]}
                ],
                "correct": [2]
            }
        }

        self.current_task = self.tasks[self.task_name]

    def reset(self):
        return self._get_obs()

    def _get_obs(self):
        return type("Obs", (), {
            "jd": self.current_task["jd"],
            "resumes": self.current_task["resumes"]
        })()

    def step(self, action_str):
        import json

        try:
            action = json.loads(action_str)
            shortlisted = action.get("shortlist", [])
            correct = self.current_task["correct"]

            if set(shortlisted) == set(correct):
                reward = 1.0
                done = True
            elif any(x in correct for x in shortlisted):
                reward = 0.5
                done = False
            else:
                reward = 0.0
                done = False

            return self._get_obs(), reward, done, {}

        except Exception as e:
            return self._get_obs(), 0.0, False, {"error": str(e)}