---
kind: upgrade-guide
description: "Steward World Host requires identity discovery from an external Ego API."
---

# Steward external Ego API identity

English | [中文](guide.zh.md)

## Change

`steward world --ego-api` previously accepted an API URL alone. The host now checks `GET /ego/identity` against the selected scene robot before it enables console tasks. Older APIs without this route cannot attach through this option.

## Migration

1. Run the World Host and its external `steward ego` process from the same updated checkout.
2. If you run a custom API, serve the JSON fields defined in [`EgoIdentity`](../../../../steward/src/steward/ego/identity.py). Return the exact robot ID and embodiment from the robot port's `GET /identity`, a fresh `instance` for each server start, and the skill names, arm parameters, recording and prediction support available on that instance. Use a URL-safe instance value and serve task routes under `/instance/<instance>`, for example `/instance/<instance>/ego/control`. An instance accepts only its own prefix.
3. Start the host with the external URL and verify that the console's robot label matches the intended scene robot before sending a task.
