"""Long-video question answering on the vidagent harness.

  data      Video-MME loading, stratified subsets, range-request video fetch, subtitles
  index     1 fps frames + SigLIP embeddings + shot segmentation, cached per video
  tools     uniform sampling, text->frame retrieval with temporal NMS, zoom, subtitle search
  agents    Planner / Grounder / Answerer on the harness Agent.ask (Pydantic-validated JSON)
  graph     LangGraph: plan -> overview -> retrieve -> ground -> (refine | answer)
  baselines blind (no video) and uniform-N frames, same VLM and prompt
  evaluate  run methods over a subset, resumable JSONL, accuracy with bootstrap CIs
"""
