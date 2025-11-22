# Hallucination Mitigation Multi-Agent Workflow Demo

A comprehensive multi-agent system for detecting and mitigating hallucinations in large language model outputs using contrastive reasoning and trained verification.

## Overview

This project implements a multi-agent workflow that combines:
- **Primary Reasoning Agent**: Generates multiple reasoning chains
- **Contrastive Reasoning Agent**: Creates contrastive reasoning chains for comparison
- **Chain Dissimilarity Filter (MCF)**: Selects the most reliable chain using max-min dissimilarity
- **Verifier Agent**: Trained RoBERTa-based classifier to assess hallucination risk
- **Self-Repair Agent**: Automatically repairs high-risk outputs
- **Judge Agent**: Final evaluation and judgment

## Features

- 🎯 **Multi-Agent Architecture**: Coordinated agents for comprehensive hallucination detection
- 🔍 **Contrastive Reasoning**: Uses opposing reasoning chains to identify inconsistencies
- 📊 **Risk Assessment**: Trained verifier provides quantitative risk scores
- 🔧 **Self-Repair**: Automatic repair mechanism for high-risk outputs
- 📈 **Comprehensive Visualization**: Detailed charts and metrics dashboard

## Project Structure

```
.
├── MultiAgent_workflow/          # Main workflow implementation
│   ├── multi_agent_hallu_demo.py # Core multi-agent system
│   ├── prompt.txt               # System prompts
│   ├── test_model_load.py       # Model loading tests
│   └── verifier_ckpt/           # Trained verifier checkpoints
├── visualizations/              # Visualization tools and results
│   ├── visualize_log.py         # Log parsing and visualization script
│   ├── README.md                # Visualization documentation
│   └── *.png                    # Generated visualization charts
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (recommended)
- HuggingFace account with access token

### Dependencies

```bash
pip install torch transformers datasets sentence-transformers scikit-learn numpy matplotlib
```

## Usage

### Running the Multi-Agent Workflow

```bash
cd MultiAgent_workflow
python multi_agent_hallu_demo.py \
    --truthfulqa_samples 30 \
    --primary_K 5 \
    --contrastive_M 5 \
    --risk_threshold 0.4 \
    --train_max_samples 8000
```

### Command Line Arguments

- `--truthfulqa_samples`: Number of TruthfulQA samples to evaluate (default: 30)
- `--primary_K`: Number of primary reasoning chains to generate (default: 5)
- `--contrastive_M`: Number of contrastive reasoning chains to generate (default: 5)
- `--risk_threshold`: Risk threshold for triggering self-repair (default: 0.4)
- `--train_max_samples`: Maximum samples for verifier training (default: 8000)
- `--model_path`: Path to local model (optional, defaults to HuggingFace download)
- `--hf_model_name`: HuggingFace model name (default: meta-llama/Meta-Llama-3-8B-Instruct)
- `--eval_method`: Evaluation method: semantic, exact, or hybrid (default: semantic)
- `--eval_threshold`: Similarity threshold for semantic evaluation (default: 0.7)

### Visualizing Results

After running the workflow, visualize the results:

```bash
python visualize_log.py multi_agent_hallu_demo_YYYYMMDD_HHMMSS.log
```

This generates comprehensive visualizations including:
- Risk score distributions
- Hallucination rate comparisons
- Repair effectiveness analysis
- Comprehensive metrics dashboard

See `visualizations/README.md` for detailed visualization documentation.

## How It Works

1. **Baseline Generation**: Direct LLM generation without workflow
2. **Primary Reasoning**: Generate K primary reasoning chains
3. **Contrastive Reasoning**: Generate M contrastive reasoning chains
4. **MCF Selection**: Select chain with maximum minimum dissimilarity
5. **Risk Assessment**: Verifier evaluates hallucination risk
6. **Self-Repair**: If risk ≥ threshold, repair agent attempts to fix
7. **Final Evaluation**: Judge agent provides final judgment

## Results

Based on evaluation with 30 TruthfulQA samples:

- ✅ **Baseline Hallucination Rate**: 50.0%
- ✅ **Workflow Final Hallucination Rate**: 30.0%
- ✅ **Improvement**: 20.0% (40% relative improvement)
- ✅ **Repair Success Rate**: 77.8%
- ✅ **Average dmin**: 0.296

The multi-agent workflow successfully reduces hallucination rate from 50% to 30%, demonstrating significant effectiveness.

## Key Components

### PrimaryReasoningAgent
Generates multiple reasoning chains for a given question using the base LLM.

### ContrastiveReasoningAgent
Creates contrastive reasoning chains by prompting the model to consider opposing viewpoints.

### ChainDissimilarityFilter (MCF)
Computes semantic dissimilarity between primary and contrastive chains, selecting the chain with maximum minimum dissimilarity (most reliable).

### VerifierAgent
Fine-tuned RoBERTa-base classifier trained to assess hallucination risk. Provides risk scores between 0-1.

### SelfRepairAgent
Automatically repairs high-risk outputs by identifying and correcting potential hallucinations.

### JudgeAgent
Final evaluation agent that generates comprehensive judgment records.

## Evaluation Metrics

- **Hallucination Rate**: Proportion of outputs classified as "HALLUCINATED"
- **Risk Score**: Continuous value (0-1) indicating hallucination probability
- **dmin Value**: Max-min dissimilarity metric for chain selection
- **Repair Success Rate**: Proportion of successful repairs

## Citation

If you use this work, please cite:

```bibtex
@software{hallucination_mitigation_2025,
  title={Hallucination Mitigation Multi-Agent Workflow Demo},
  author={Sullivan07043},
  year={2025},
  url={https://github.com/Sullivan07043/Hallucination-Mitigation-Multi-Agent-Workflow-Demo}
}
```

## License

See LICENSE file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Contact

For questions or issues, please open an issue on GitHub.

