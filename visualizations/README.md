# Multi-Agent Hallucination Detection System - Visualization Results

## Generated Visualization Charts

### 1. `dashboard.png` - Comprehensive Metrics Dashboard
- **Baseline Hallucination Rate**: Hallucination rate using direct Llama-3 generation (50.0%)
- **Workflow Final Hallucination Rate**: Final hallucination rate after multi-agent workflow processing (30.0%)
- **Improvement**: Improvement of workflow compared to baseline (20.0%)
- **Repair Success Rate**: Proportion of successful risk reduction by self-repair agent (77.8%)
- **Average dmin**: Average dmin value selected by MCF (Max-Min Dissimilarity) (0.296)
- **Repaired Questions**: Number of questions that required repair (18/30)
- **Risk Score Box Plot**: Comparison of risk score distributions across three methods

### 2. `risk_distribution.png` - Risk Score Distribution
Histograms showing risk score distributions for three methods:
- **Baseline**: Risk score distribution from direct generation
- **Workflow Initial (After MCF)**: Risk score distribution after MCF filtering
- **Workflow Final (After Repair)**: Final risk score distribution after self-repair

### 3. `hallucination_rate_comparison.png` - Hallucination Rate Comparison
Bar chart comparing hallucination rates across three methods:
- Baseline: 50.0%
- Workflow Initial (After MCF): 60.0%
- Workflow Final (After Repair): 30.0%

### 4. `risk_trend_by_question.png` - Risk Score Trend by Question
Line chart showing risk score changes for each of the 30 questions:
- Red line: Baseline risk scores
- Orange line: Workflow initial risk scores (After MCF)
- Green line: Workflow final risk scores (After Repair)
- Purple stars: Mark questions that required repair

### 5. `repair_effectiveness.png` - Repair Effectiveness Analysis
Contains two subplots:
- **Risk Comparison Before vs After Repair**: Bar chart showing risk scores before and after repair for each repaired question
- **Repair Effectiveness Scatter Plot**: Scatter plot showing the relationship between risk scores before and after repair
  - Green points: Successful repair (risk reduced)
  - Red points: Failed repair (risk increased or unchanged)

### 6. `dmin_distribution.png` - dmin Value Distribution
Histogram showing the distribution of dmin values (Max-Min Dissimilarity) selected by MCF, used to evaluate reasoning chain diversity.

## Usage

```bash
# Visualize a specific log file
python visualize_log.py multi_agent_hallu_demo_20251118_020203.log

# Or run directly (defaults to log file in current directory)
python visualize_log.py
```

## Key Metrics Interpretation

1. **Hallucination Rate**: Proportion of questions classified as "HALLUCINATED"
2. **Risk Score**: Value between 0-1, higher values indicate greater hallucination risk
3. **dmin Value**: Max-Min Dissimilarity, used to select the most reliable reasoning chain
4. **Repair Success Rate**: Proportion of repaired questions where risk was reduced, out of all repaired questions

## Results Summary

Based on this run:
- ✅ **Baseline Hallucination Rate**: 50.0%
- ✅ **Workflow Final Hallucination Rate**: 30.0%
- ✅ **Improvement**: 20.0% (40% relative improvement)
- ✅ **Repair Success Rate**: 77.8%
- ✅ **Average dmin**: 0.296

The multi-agent workflow successfully reduced the hallucination rate from 50% to 30%, demonstrating the system's effectiveness.
