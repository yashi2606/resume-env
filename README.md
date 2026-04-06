---
title: Resume Env
emoji: 🐨
colorFrom: blue
colorTo: green
sdk: docker
app_file: app.py
---

# Resume Screening AI Environment

## Description
This environment simulates a real-world resume screening task where an AI agent must shortlist candidates based on job description.

## Tasks
- Easy: Single skill match
- Medium: Multiple candidates match
- Hard: Full-stack filtering

## Action Space
Agent outputs:
{
  "shortlist": [candidate_ids],
  "reason": "text"
}

## Observation Space
{
  "jd": job description,
  "resumes": list of candidates
}

## Reward
- Correct shortlist → 1.0
- Partial match → 0.0–1.0
- Wrong → 0.0

## Setup
Runs via Docker on Hugging Face Spaces.

## Baseline Results

- Easy: 1.00
- Medium: 0.50
- Hard: 1.00