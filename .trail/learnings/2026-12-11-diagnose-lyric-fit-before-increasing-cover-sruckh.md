---
title: Diagnose lyric fit before increasing cover guidance
author: Sruckh
date: 2026-12-11
branch: main
cost: { minutes: 6, tokens: 67280 }
id: l-7a9c0d31
scope: repo
status: active
src: agent
touches:
  - ".outline/cover-lyrics-research.md"
  - worker/modes.py
  - worker/handler.py
---

## Decided
- For the current lyric-adherence investigation, inspect the saved request, score sections, truncation and phrase fit before proposing stronger guidance. Official YuE2 guidance recommends replacement lyrics with compatible phrasing, syllables and stresses; higher CFG is not a dedicated lyric-accuracy control. This is an investigation recommendation, not approval to change defaults or run paid jobs.

In the code:
- worker/modes.py:274-285 selects supplied lyrics independently of the transcribed melody; worker/handler.py:163-172 forwards those conditions and cfg_scale.
- The existing Outline listening-test record (58c951a6-cf75-489f-8d6e-9948590715de) reports clear words at cfg_scale=3 and slurred/dropped words at 6 on a different song. Do not generalize either result into a universal optimum.
- Full research and proposed experiments are in Outline memory 3453abe6-0759-47f1-a65e-cc4b3717dee6.

## Tried and ruled out
- Rejected increasing CFG as an automatic fix: it strengthens style and lyrics together, and existing listening evidence shows excessive guidance can worsen intelligibility.
- Rejected treating forced alignment of replacement words to the original recording as ground truth: those words were not sung there. Map their phrases to musical phrases instead.

## Watch out
- No audio was listened to or generated in this investigation. The supplied MP3 alone cannot establish why a particular generated take lost words; obtain the exact submitted lyrics and failed take before claiming a cause.
- Never silently rewrite user lyrics or globally merge repeated melody notes. Any rhythm or wording adaptation needs review, and experiments need authorization.
