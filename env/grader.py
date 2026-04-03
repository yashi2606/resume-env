def grade(action, task):
    score = 0

    if action.get("shortlist") == task["answer"]:
        score += 0.7

    if "reason" in action:
        score += 0.3

    return min(score, 1.0)