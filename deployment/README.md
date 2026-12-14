# Live model service

[Launch the public demo](https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/).

The browser sends four public signal masks, the current readings, a model name and a training seed. The service runs a forward pass on the server. The secret remains in the browser. The hosted service uses CPU arithmetic on the T4-trained model weights. It does not run training or require a GPU.

Run `python deployment/export.py` after installing the study dependencies. This produces a self-contained Worker ES module at `deployment/worker.mjs`. Keep the generated file on the server because it contains model parameters. Its default export implements the Fetch API.

## Prediction API

```sh
curl -X POST https://rlvb-evidence-lab.shimmeringflea64.chatgpt.site/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"method":"grpo_line","seed":7,"layout":[3,5,9,8],"history":[-1,0,0,-1]}'
```

- Choose `untrained`, `reinforce`, `grpo`, `grpo_line`, `em` or `em_line`. Seeds are 7, 17, 27, 37 and 47.
- Each mask is an integer from 1 through 14. Its low four bits identify which candidates return a positive reading. History entries are 0 for unread, 1 for positive and −1 for negative.
- The response includes the predicted belief mask, action, belief probability and action probability conditional on the belief. Actions 0–3 probe sensors and 4–7 commit to candidates A–D. The example returns mask 4 and action 6, identifying C.
- `GET /api/health` reports model availability. The study dashboards, report and presentation live at `/results/`, `/cpu/`, `/report.pdf` and `/present/`.
