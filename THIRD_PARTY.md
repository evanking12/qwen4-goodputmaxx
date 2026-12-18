# Sources and acknowledgments

This independent serving experiment uses the Qwen4-35B-A3B model family. It distributes code, configuration, learned serving-policy parameters, case identifiers and derived measurements. Model weights, the Strata terminal package, original benchmark text, answer keys and submitted programs are excluded.

- [Strata](https://github.com/Niko1221/Strata/commit/3f72fa282604d2405e00a73c928c5076bc0c0df0) by Niko1221 and contributors supplies the engine base. [Its MIT notice](runtime/STRATA-LICENSE) accompanies the patch and adapted code.
- Model files come from [Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Consult their distribution terms before downloading or redistributing weights.
- The holdout uses [GSM8K](https://github.com/openai/grade-school-math) ([notice](evaluation/LICENSE-gsm8k)), [CRUXEval](https://github.com/facebookresearch/cruxeval) ([notice](evaluation/LICENSE-cruxeval)) and [IFEval](https://github.com/google-research/google-research/tree/master/instruction_following_eval) ([notice](evaluation/LICENSE-ifeval)). The setup script fetches English sentence tables from [NLTK Data](https://github.com/nltk/nltk_data).
- The external evaluations use [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) with [Math-Verify](https://github.com/huggingface/Math-Verify), [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), [BFCL](https://github.com/ShishirPatil/gorilla) and [MMLU-Pro](https://github.com/TIGER-AI-Lab/MMLU-Pro). Load generation used [NVIDIA AIPerf](https://github.com/ai-dynamo/aiperf).
- The optional client integration targets [OpenCode](https://opencode.ai/). All third-party projects and data retain their respective terms.

[Source revisions](results/sources.json) · [Evaluation file hashes](evaluation/sources.sha256)
