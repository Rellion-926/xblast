# Dependencies and model assets

| Component | Use | Distribution |
| --- | --- | --- |
| Qualcomm QAIRT/QNN 2.41 | Runtime headers, HTP libraries, graph compilation | Obtain from Qualcomm under its terms; not included |
| nlohmann/json 3.11.3 | JSON parsing | Two required headers in `third_party/nlohmann/`; upstream MIT notices retained |
| MLLM QNN AOT extensions | Qwen3 target and DFlash graph generation | Compatible external backend required; not included |
| NumPy, PyTorch, ONNX, safetensors, Transformers | Export, calibration, reference checks | Install separately; each retains its own license |
| Qwen3/Qwen3.5, DFlash, EAGLE-3 checkpoints | Targets, MTP heads, and drafters | Obtain from original distributors under their model licenses |

Use the tokenizer and embeddings from the selected checkpoint. Model weights, tokenizer assets, SDK libraries, and compiled graphs are not redistributed in the source tree. The minimal JSON headers are retained so the C++ runtime can build without downloading a dependency during configuration.

No project-level license is assigned. Existing third-party notices are preserved; historical binary releases are separate from the current source distribution.
