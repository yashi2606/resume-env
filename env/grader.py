def grade(action, correct):
    predicted = set(action.get("shortlist", []))
    correct = set(correct)

    if not predicted:
        return 0.0

    if predicted == correct:
        return 1.0

    # partial score
    intersection = len(predicted & correct)
    return round(intersection / len(correct), 2)